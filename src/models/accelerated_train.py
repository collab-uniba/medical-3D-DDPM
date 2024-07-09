import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from monai.utils import set_determinism
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from generative.inferers import DiffusionInferer
from generative.networks.schedulers import DDPMScheduler, DDIMScheduler

from src.models.ddpm.ddpm import build_diffusion_model
from src.data.data_loader_creator import create_data_loader,load_pickled_dataset

from src.models.utils import load_config, save_plot, get_save_path, flatten_dict

import mlflow
import mlflow.pytorch

from accelerate import Accelerator
from accelerate.utils import set_seed

# device = torch.device("cuda")
# set_determinism(42)

def training(model, tensor_depth, tensor_height, tensor_width, inferer, train_loader, val_loader, optimizer, scheduler, n_epochs, val_interval, num_inference_steps, save_path, accelerator):
    #scaler = GradScaler()
    total_start = time.time()
    epoch_loss_list = []
    val_epoch_loss_list = []
    
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=70)
        progress_bar.set_description(f"Epoch {epoch}")
        for step, batch in progress_bar:
            images = batch["image"]
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=True):
                # Generate random noise
                noise = torch.randn_like(images)

                # Create timesteps
                timesteps = torch.randint(
                    0, inferer.scheduler.num_train_timesteps, (images.shape[0],), device=accelerator.device
                ).long()

                # Get model prediction
                noise_pred = inferer(inputs=images, diffusion_model=model, noise=noise, timesteps=timesteps)

                loss = F.mse_loss(noise_pred.float(), noise.float())

            # Usa Accelerator per il backward e l'update
            accelerator.backward(loss)
            optimizer.step()
            epoch_loss += loss.item()
            progress_bar.set_postfix({"loss": epoch_loss / (step + 1)})

        epoch_loss_list.append(epoch_loss / (step + 1))
        if accelerator.is_main_process:
            mlflow.log_metric("train_loss", epoch_loss / (step + 1), step=epoch)

        if (epoch + 1) % val_interval == 0:
            model.eval()
            val_epoch_loss = 0
            for step, batch in enumerate(val_loader):
                images = batch["image"]
                noise = torch.randn_like(images)
                with torch.no_grad():
                    with autocast(enabled=True):
                        timesteps = torch.randint(
                            0, inferer.scheduler.num_train_timesteps, (images.shape[0],), device=accelerator.device
                        ).long()

                        # Get model prediction
                        noise_pred = inferer(inputs=images, diffusion_model=model, noise=noise, timesteps=timesteps)
                        val_loss = F.mse_loss(noise_pred.float(), noise.float())

                val_epoch_loss += val_loss.item()
                progress_bar.set_postfix({"val_loss": val_epoch_loss / (step + 1)})
            val_epoch_loss_list.append(val_epoch_loss / (step + 1))
            if accelerator.is_main_process:
                mlflow.log_metric("val_loss", val_epoch_loss / (step + 1), step=epoch)

            # Sampling image during training
            image = torch.randn((1, 1, tensor_depth, tensor_height, tensor_width), device=accelerator.device)
            image = image
            scheduler.set_timesteps(num_inference_steps=num_inference_steps)
            with autocast(enabled=True):
                image = inferer.sample(input_noise=image, diffusion_model=model, scheduler=scheduler)

            # Move image to CPU and squeeze dimensions
            image = image.squeeze().cpu().numpy()

            # Create a figure with three subplots
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

            # Sagittal view (YZ plane)
            sagittal_slice = image[tensor_depth//2, :, :]
            ax1.imshow(sagittal_slice, cmap="gray", aspect="equal")
            ax1.set_title("Sagittal")
            ax1.axis("off")

            # Coronal view (XZ plane)
            coronal_slice = image[:, tensor_height//2, :]
            ax2.imshow(coronal_slice, cmap="gray", aspect="equal")
            ax2.set_title("Coronal")
            ax2.axis("off")

            # Axial view (XY plane)
            axial_slice = image[:, :, tensor_width//2]
            ax3.imshow(axial_slice, cmap="gray", aspect="equal")
            ax3.set_title("Axial")
            ax3.axis("off")

            # Adjust layout and save
            plt.tight_layout()
            if accelerator.is_main_process:
                save_plot(fig, f'sample_epoch_{epoch+1}.png', save_path)
                mlflow.log_artifact(f'{save_path}/sample_epoch_{epoch+1}.png')
            plt.close(fig)  # Close the figure to free up memory

    total_time = time.time() - total_start
    print(f"train completed, total time: {total_time}.")

    # Wait for all processes to reach this point
    accelerator.wait_for_everyone()

    # Unwrap the model before saving
    unwrapped_model = accelerator.unwrap_model(model)

    if accelerator.is_main_process:
        # Learning curves
        fig, ax = plt.subplots()
        ax.set_title("Learning Curves", fontsize=20)
        ax.plot(np.linspace(1, n_epochs, n_epochs), epoch_loss_list, color="C0", linewidth=2.0, label="Train")
        ax.plot(
            np.linspace(val_interval, n_epochs, int(n_epochs / val_interval)),
            val_epoch_loss_list,
            color="C1",
            linewidth=2.0,
            label="Validation",
        )
        ax.set_xlabel("Epochs", fontsize=16)
        ax.set_ylabel("Loss", fontsize=16)
        ax.legend(prop={"size": 14})
        save_plot(fig, 'learning_curves.png', save_path)
        mlflow.log_artifact(f'{save_path}/learning_curves.png')
        mlflow.log_params({
            "n_epochs": n_epochs,
            "val_interval": val_interval,
            "num_inference_steps": num_inference_steps,
            "total_time": total_time
        })
        mlflow.pytorch.log_model(unwrapped_model, "model")
        torch.save(
              unwrapped_model.state_dict(),
              os.path.join(save_path, "model.pth"),
        )
    return model

def sampling(model, scheduler, inferer, num_inference_steps, tensor_depth, tensor_height, tensor_width, accelerator):
    model.eval()
    noise = torch.randn((1, 1, tensor_depth, tensor_height, tensor_width), device=accelerator.device)
    noise = noise
    scheduler.set_timesteps(num_inference_steps=num_inference_steps)
    image = inferer.sample(input_noise=noise, diffusion_model=model, scheduler=scheduler)
    return image


def main(config_path):
    accelerator = Accelerator()
    mlflow.start_run()
    config = load_config(config_path=config_path)
    save_path = get_save_path()

    batch_size = config['data']['batch_size']
    shuffle_train = config['data']['shuffle']
    num_workers = config['data']['num_workers']
    persistent_workers = config['data']['persistent_workers']

    tensor_depth = config['model']['tensor_depth']
    tensor_height = config['model']['tensor_height']
    tensor_width = config['model']['tensor_width']

    n_epochs=config['training']['n_epochs']
    num_inference_steps=config['training']['num_inference_steps']
    val_interval=config['training']['val_interval']
    num_train_timesteps=config['training']['num_train_timesteps']
    schedule=config['training']['schedule']
    beta_start=config['training']['beta_start']
    beta_end=config['training']['beta_end']
    lr=config['training']['lr']
    training_dataset_path=config['training']['training_dataset_path']
    validation_dataset_path=config['training']['validation_dataset_path']

    model = build_diffusion_model(
        spatial_dims=config['model']['spatial_dims'],
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels'],
        num_channels=config['model']['num_channels'],
        attention_levels=config['model']['attention_levels'],
        num_head_channels=config['model']['num_head_channels'],
        num_res_blocks=config['model']['num_res_blocks'],
    )
    # model.to(device)

    train_ds = load_pickled_dataset(training_dataset_path)
    val_ds = load_pickled_dataset(validation_dataset_path)
    # Create DataLoaders using the configuration values
    train_loader = create_data_loader(train_ds, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers, persistent_workers=persistent_workers)
    val_loader = create_data_loader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=persistent_workers)


    scheduler = DDPMScheduler(num_train_timesteps=num_train_timesteps, schedule=schedule, beta_start=beta_start, beta_end=beta_end)
    inferer = DiffusionInferer(scheduler)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=float(lr))
    # Prepara il modello, l'ottimizzatore e i dataloader con Accelerator
    model, optimizer, train_loader, val_loader = accelerator.prepare(
        model, optimizer, train_loader, val_loader
    )
    flat_config = flatten_dict(config)
    mlflow.log_params(flat_config)

    training(model, tensor_depth, tensor_height, tensor_width, inferer, train_loader, val_loader, optimizer, scheduler, 
             n_epochs=n_epochs, val_interval=val_interval, 
             num_inference_steps=num_inference_steps, save_path=save_path, accelerator=accelerator)
    # Wait for all processes to finish training
    accelerator.wait_for_everyone()

    # Only end the MLflow run on the main process
    if accelerator.is_main_process:
        mlflow.end_run()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Train a DDPM model.")
    parser.add_argument('--config', default='src/config.yaml', type=str, required=False, help='Path to the config.yaml file')
    set_seed(42)
    args = parser.parse_args()
    main(config_path=args.config)
