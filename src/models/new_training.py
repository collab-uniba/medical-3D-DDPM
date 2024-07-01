import os
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from monai.apps import DecathlonDataset
from monai.config import print_config
from monai.data import DataLoader
from monai.transforms import (
    EnsureChannelFirstd,
    CenterSpatialCropd,
    Compose,
    Lambdad,
    LoadImaged,
    Resized,
    ScaleIntensityd,
)
from monai.utils import set_determinism
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from generative.inferers import DiffusionInferer
from generative.networks.schedulers import DDPMScheduler, DDIMScheduler

from src.models.ddpm.ddpm import build_diffusion_model
from src.data.data_loader_creator import create_monai_dataset, create_data_loader

from src.models.utils import load_config, save_plot, get_save_path, plot_and_save_samples, flatten_dict

import mlflow
import mlflow.pytorch

device = torch.device("cuda")

def training(model, inferer, train_loader, val_loader, optimizer, scheduler, n_epochs, val_interval, num_inference_steps, save_path):
    scaler = GradScaler()
    total_start = time.time()
    epoch_loss_list = []
    val_epoch_loss_list = []
    
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=70)
        progress_bar.set_description(f"Epoch {epoch}")
        for step, batch in progress_bar:
            images = batch["image"].to(device)
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=True):
                # Generate random noise
                noise = torch.randn_like(images).to(device)

                # Create timesteps
                timesteps = torch.randint(
                    0, inferer.scheduler.num_train_timesteps, (images.shape[0],), device=images.device
                ).long()

                # Get model prediction
                noise_pred = inferer(inputs=images, diffusion_model=model, noise=noise, timesteps=timesteps)

                loss = F.mse_loss(noise_pred.float(), noise.float())

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

            progress_bar.set_postfix({"loss": epoch_loss / (step + 1)})
        epoch_loss_list.append(epoch_loss / (step + 1))
        mlflow.log_metric("train_loss", epoch_loss / (step + 1), step=epoch)

        if (epoch + 1) % val_interval == 0:
            model.eval()
            val_epoch_loss = 0
            for step, batch in enumerate(val_loader):
                images = batch["image"].to(device)
                noise = torch.randn_like(images).to(device)
                with torch.no_grad():
                    with autocast(enabled=True):
                        timesteps = torch.randint(
                            0, inferer.scheduler.num_train_timesteps, (images.shape[0],), device=images.device
                        ).long()

                        # Get model prediction
                        noise_pred = inferer(inputs=images, diffusion_model=model, noise=noise, timesteps=timesteps)
                        val_loss = F.mse_loss(noise_pred.float(), noise.float())

                val_epoch_loss += val_loss.item()
                progress_bar.set_postfix({"val_loss": val_epoch_loss / (step + 1)})
            val_epoch_loss_list.append(val_epoch_loss / (step + 1))
            mlflow.log_metric("val_loss", val_epoch_loss / (step + 1), step=epoch)

            # Sampling image during training
            image = torch.randn((1, 1, 32, 40, 32))
            image = image.to(device)
            scheduler.set_timesteps(num_inference_steps=num_inference_steps)
            with autocast(enabled=True):
                image = inferer.sample(input_noise=image, diffusion_model=model, scheduler=scheduler)

            fig, ax = plt.subplots(figsize=(2, 2))
            ax.imshow(image[0, 0, :, :, 15].cpu(), vmin=0, vmax=1, cmap="gray")
            ax.axis("off")
            save_plot(fig, f'sample_epoch_{epoch+1}.png', save_path)
            mlflow.log_artifact(f'{save_path}/sample_epoch_{epoch+1}.png')

    total_time = time.time() - total_start
    print(f"train completed, total time: {total_time}.")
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
    mlflow.pytorch.log_model(model, "model")
    torch.save(
          model.state_dict(),
          os.path.join(save_path, "model.pth"),
    )
    return model

def sampling(model, scheduler, inferer, num_inference_steps):
    model.eval()
    noise = torch.randn((1, 1, 32, 40, 32))
    noise = noise.to(device)
    scheduler.set_timesteps(num_inference_steps=num_inference_steps)
    image = inferer.sample(input_noise=noise, diffusion_model=model, scheduler=scheduler)
    return image


def main(config_path):
    mlflow.start_run()
    config = load_config(config_path=config_path)
    save_path = get_save_path()
    model = build_diffusion_model(
        spatial_dims=config['model']['spatial_dims'],
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels'],
        num_channels=config['model']['num_channels'],
        attention_levels=config['model']['attention_levels'],
        num_head_channels=config['model']['num_head_channels'],
        num_res_blocks=config['model']['num_res_blocks'],
    )
    model.to(device)


    ############### START DATA MANAGEMENT PHASE ###################
    data_transform = Compose(
        [
            LoadImaged(keys=["image"]),
            Lambdad(keys="image", func=lambda x: x[:, :, :, 1]),
            EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
            ScaleIntensityd(keys=["image"]),
            CenterSpatialCropd(keys=["image"], roi_size=[160, 200, 155]),
            Resized(keys=["image"], spatial_size=(32, 40, 32)),
        ]
    )

    train_ds = DecathlonDataset(
        root_dir=save_path, task="Task01_BrainTumour", transform=data_transform, section="training", download=True
    )
    val_ds = DecathlonDataset(
        root_dir=save_path, task="Task01_BrainTumour", transform=data_transform, section="validation", download=True
    )

    train_loader = create_data_loader(train_ds, batch_size=1, shuffle=True, num_workers=8, persistent_workers=True)
    val_loader = create_data_loader(val_ds, batch_size=1, shuffle=False, num_workers=8, persistent_workers=True)
    ############### END DATA MANAGEMENT PHASE ###################


    scheduler = DDPMScheduler(num_train_timesteps=config['training']['num_train_timesteps'], schedule=config['training']['schedule'], beta_start=config['training']['beta_start'], beta_end=config['training']['beta_end'])
    inferer = DiffusionInferer(scheduler)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=float(config['training']['lr']))

    flat_config = flatten_dict(config)
    mlflow.log_params(flat_config)

    training(model, inferer, train_loader, val_loader, optimizer, scheduler, 
             n_epochs=config['training']['n_epochs'], val_interval=config['training']['val_interval'], 
             num_inference_steps=config['training']['num_inference_steps'], save_path=save_path)
    mlflow.end_run()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Train a DDPM model.")
    parser.add_argument('--config', default='src/config.yaml', type=str, required=False, help='Path to the config.yaml file')
    args = parser.parse_args()
    main(config_path=args.config)
