import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from torch.cuda.amp import autocast
from tqdm import tqdm

from generative.inferers import DiffusionInferer
from generative.networks.schedulers import DDPMScheduler, DDIMScheduler

from src.models.ddpm.ddpm import build_diffusion_model
from src.data.data_loader_creator import create_data_loader,load_pickled_dataset

from src.models.utils import load_config, save_learning_curve, get_save_path, flatten_dict, visualize_and_save_3d_image

import mlflow
import mlflow.pytorch

from accelerate import Accelerator, DistributedDataParallelKwargs, GradScalerKwargs
from accelerate.utils import set_seed

from datetime import datetime

kwargs = [
            DistributedDataParallelKwargs(find_unused_parameters=True),
        ]
accelerator = Accelerator(kwargs_handlers=kwargs, mixed_precision="fp16")
device = accelerator.device

set_seed(42)


def training(model, tensor_depth, tensor_height, tensor_width, inferer, train_loader, val_loader, optimizer, scheduler, n_epochs, val_interval, num_inference_steps, save_path):
    total_start = time.time()
    epoch_loss_list = []
    val_epoch_loss_list = []
    train_losses = []
    val_losses = []
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=70)
        progress_bar.set_description(f"Epoch {epoch}")
        for step, batch in progress_bar:
            images = batch["image"].to(device)
            optimizer.zero_grad(set_to_none=True)

            with accelerator.autocast():
                noise = torch.randn_like(images).to(device)
                timesteps = torch.randint(
                    0, inferer.scheduler.num_train_timesteps, (images.shape[0],), device=images.device
                ).long()
                noise_pred = inferer(inputs=images, diffusion_model=model, noise=noise, timesteps=timesteps)
                loss = F.mse_loss(noise_pred.float(), noise.float())
                loss = loss.view(1)  # Rende loss un tensore 1-d

            accelerator.backward(loss)
            optimizer.step()
            
            train_losses.append(accelerator.gather(loss).mean().item())

            progress_bar.set_postfix({"loss": sum(train_losses) / len(train_losses)})

        epoch_loss = sum(train_losses) / len(train_losses)
        epoch_loss_list.append(epoch_loss)

        if accelerator.is_local_main_process:
            mlflow.log_metric("train_loss", epoch_loss / (step + 1), step=epoch)

        if (epoch + 1) % val_interval == 0:
            model.eval()
            val_epoch_loss = 0
            for step, batch in enumerate(val_loader):
                images = batch["image"].to(device)
                noise = torch.randn_like(images).to(device)
                with torch.no_grad():
                    with accelerator.autocast():
                        timesteps = torch.randint(
                            0, inferer.scheduler.num_train_timesteps, (images.shape[0],), device=images.device
                        ).long()

                        # Get model prediction
                        noise_pred = inferer(inputs=images, diffusion_model=model, noise=noise, timesteps=timesteps)
                        val_loss = F.mse_loss(noise_pred.float(), noise.float())
                        val_loss = val_loss.view(1)

                gathered_val_losses = accelerator.gather(val_loss)
                val_losses.append(gathered_val_losses.mean().item())

            val_epoch_loss = sum(val_losses) / len(val_losses)
            val_epoch_loss_list.append(val_epoch_loss)

            if accelerator.is_local_main_process:
                mlflow.log_metric("val_loss", val_epoch_loss, step=epoch)
                progress_bar.set_postfix({"val_loss": val_epoch_loss})

            # Sampling image during training
            image = torch.randn((1, 1, tensor_depth, tensor_height, tensor_width))
            image = image.to(device)
            scheduler.set_timesteps(num_inference_steps=num_inference_steps)
            with accelerator.autocast():
                image = inferer.sample(input_noise=image, diffusion_model=model, scheduler=scheduler)

            saved_image_path = visualize_and_save_3d_image(
                image, 
                epoch, 
                save_path, 
                tensor_depth, 
                tensor_height, 
                tensor_width
            )

            if accelerator.is_local_main_process:
                mlflow.log_artifact(saved_image_path)

    total_time = time.time() - total_start
    print(f"train completed, total time: {total_time}.")
    saved_curve_path = save_learning_curve(n_epochs, epoch_loss_list, val_interval, val_epoch_loss_list, save_path)

    if accelerator.is_local_main_process:
        # Unwrap the model
        unwrapped_model = accelerator.unwrap_model(model)
        
        # Make sure to remove any remaining wrappers
        while hasattr(unwrapped_model, "module"):
            unwrapped_model = unwrapped_model.module
        
        # Move the model to CPU and set to eval mode
        unwrapped_model = unwrapped_model.cpu().eval()
        
        # Disable gradient computation
        with torch.no_grad():
            # Save the model state dict
            torch.save(
                unwrapped_model.state_dict(),
                os.path.join(save_path, "model.pth"),
            )
            
            # Log the model with MLflow
            mlflow.pytorch.log_model(unwrapped_model, "model")

        mlflow.log_artifact(saved_curve_path)
        mlflow.log_params({
            "n_epochs": n_epochs,
            "val_interval": val_interval,
            "num_inference_steps": num_inference_steps,
            "total_time": total_time
        })


def create_mlflow_experiment(experiment_name):
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(experiment_name)
    mlflow.set_experiment(experiment_name)


def main(config_path):

    current_time = datetime.now().strftime("%Y%m%d_%H_%M")
    experiment_name = f"training_{current_time}"

    if accelerator.is_main_process:
        create_mlflow_experiment(experiment_name)

    accelerator.wait_for_everyone()

    with mlflow.start_run(run_name=experiment_name):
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
        model.to(device)

        train_ds = load_pickled_dataset(training_dataset_path)
        val_ds = load_pickled_dataset(validation_dataset_path)

        train_loader = create_data_loader(train_ds, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers, persistent_workers=persistent_workers)
        val_loader = create_data_loader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=persistent_workers)

        scheduler = DDPMScheduler(num_train_timesteps=num_train_timesteps, schedule=schedule, beta_start=beta_start, beta_end=beta_end)
        inferer = DiffusionInferer(scheduler)
        optimizer = torch.optim.Adam(params=model.parameters(), lr=float(lr))

        flat_config = flatten_dict(config)

        if accelerator.is_local_main_process:
            mlflow.log_params(flat_config)

        # Starting the training
        training(model, tensor_depth, tensor_height, tensor_width, inferer, train_loader, val_loader, optimizer, scheduler, 
                n_epochs=n_epochs, val_interval=val_interval, 
                num_inference_steps=num_inference_steps, save_path=save_path)
        

    if accelerator.is_local_main_process:
        mlflow.end_run()

if __name__ == '__main__':
    import argparse
    torch.cuda.empty_cache()
    parser = argparse.ArgumentParser(description="Train a DDPM model.")
    parser.add_argument('--config', default='src/config.yaml', type=str, required=False, help='Path to the config.yaml file')
    args = parser.parse_args()
    main(config_path=args.config)
