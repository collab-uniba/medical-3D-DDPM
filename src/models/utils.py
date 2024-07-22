import yaml
import os
import matplotlib.pyplot as plt
from datetime import datetime
import torch
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast
import numpy as np
from src.models.ddpm.ddpm import build_diffusion_model
import nibabel as nib


def flatten_dict(d, parent_key='', sep='_'):
    """Helper function to flatten nested dictionaries."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

def load_config(config_path):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def get_save_path():
    current_time = datetime.now()
    date_string = current_time.strftime("%Y%m%d")
    time_string = current_time.strftime("%H_%M")
    save_path = f"src/models/training_{date_string}_{time_string}"
    os.makedirs(save_path, exist_ok=True) 
    return os.path.abspath(save_path) 

def save_learning_curve(n_epochs, epoch_loss_list, val_interval, val_epoch_loss_list, save_path):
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
    
    plt.tight_layout()
    filename = 'learning_curves.png'
    full_path = f'{save_path}/{filename}'
    plt.savefig(full_path)
    plt.close(fig)  # Close the figure to free up memory
    
    return full_path


def visualize_and_save_3d_image(image, epoch, save_path, tensor_depth, tensor_height, tensor_width):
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
    filename = f'sample_epoch_{epoch+1}.png'
    full_path = f'{save_path}/{filename}'
    plt.savefig(full_path)
    plt.close(fig)  # Close the figure to free up memory

    return full_path


def sampling(model, scheduler, inferer, num_inference_steps, tensor_depth, tensor_height, tensor_width, device):
    model.eval()
    noise = torch.randn((1, 1, tensor_depth, tensor_height, tensor_width))
    noise = noise.to(device)
    scheduler.set_timesteps(num_inference_steps=num_inference_steps)
    with autocast(enabled=True):
        image = inferer.sample(input_noise=noise, diffusion_model=model, scheduler=scheduler)
    return image

def save_as_nii(image, filename):
    image_np = image.cpu().numpy()
    image_np = np.squeeze(image_np)
    nii_image = nib.Nifti1Image(image_np, affine=np.eye(4))
    nib.save(nii_image, filename)


def load_model(model_path, config, device):
    model = build_diffusion_model(
        spatial_dims=config['model']['spatial_dims'],
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels'],
        num_channels=config['model']['num_channels'],
        attention_levels=config['model']['attention_levels'],
        num_head_channels=config['model']['num_head_channels'],
        num_res_blocks=config['model']['num_res_blocks'],
    )
    model.load_state_dict(torch.load(model_path))
    model.to(device)
    return model