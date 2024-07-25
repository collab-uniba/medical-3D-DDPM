import argparse
import os
from .utils import sampling, load_config, load_model, save_as_nii
from generative.inferers import DiffusionInferer
from generative.networks.schedulers import DDPMScheduler, DDIMScheduler
import torch
from src.data.data_loader_creator import create_monai_dataset, load_pickled_dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityd
)

def save_synthetic_dataset(config):
    save_path = config['metrics']['synth_dataset']
    create_monai_dataset(
        folder_path=config['data']['synth_dataset_save_path'], 
        label=config['data']['label'], 
        extension=config['data']['extension'], 
        transform=Compose([
            LoadImaged(keys=["image"]), 
            EnsureChannelFirstd(keys=["image"]),
            ScaleIntensityd(keys=["image"]),
        ]), 
        save_path=save_path
    )
    return save_path

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = config['data']['synth_dataset_save_path']
    config = load_config(config_path=args.config)
    model = load_model(model_path=args.model_path, config=config, device=device)

    beta_start = config['training']['beta_start']
    beta_end = config['training']['beta_end']
    schedule = config['training']['schedule']
    num_inference_steps = config['training']['num_inference_steps']
    num_train_timesteps = config['training']['num_train_timesteps']
    tensor_depth = config['model']['tensor_depth']
    tensor_height = config['model']['tensor_height']
    tensor_width = config['model']['tensor_width']

    scheduler = DDPMScheduler(num_train_timesteps, schedule=schedule, beta_start=beta_start, beta_end=beta_end)
    inferer = DiffusionInferer(scheduler)

    os.makedirs(output_dir, exist_ok=True)

    for i in range(args.num_samples):
        image = sampling(model, scheduler, inferer, num_inference_steps, tensor_depth, tensor_height, tensor_width, device)
        
        # Generate a unique filename
        sample_number = 1
        while True:
            save_path = os.path.join(output_dir, f'sample_{sample_number}.nii.gz')
            if not os.path.exists(save_path):
                break
            sample_number += 1
        
        save_as_nii(image, save_path)
        print(f"Saved sample {i+1} to {save_path}")

    save_synthetic_dataset(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Sample images using a trained model')
    parser.add_argument('--config', type=str, default='src/config.yaml', help='Path to the configuration file')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model')
    parser.add_argument('--num_samples', type=int, default=1, help='Number of samples to generate')

    args = parser.parse_args()
    main(args)