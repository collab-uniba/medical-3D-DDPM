import argparse
import random
import pickle
import torch
import csv
import os
from monai.data import Dataset, DataLoader
from generative.metrics import MMDMetric, FIDMetric, SSIMMetric
from monai.networks.nets import DenseNet121
import numpy as np
import yaml
from src.data.data_loader_creator import create_monai_dataset, load_pickled_dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityd
)
from torch.utils.data import Subset


def load_config(config_path):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def get_features(images, model):
    if images.dim() == 4:  # (B, D, H, W)
        images = images.unsqueeze(1)  # Add channel dim
    elif images.dim() == 5 and images.shape[1] != 1:  # (B, C, D, H, W) with C != 1
        images = images[:, 0:1, ...]  # Take only the first channel
    return model(images)

def save_metrics_to_csv(metrics, referred_training, csv_path):
    num_samples, mmd_mean, mmd_std, fid_score, ssim_mean, ssim_std = metrics
    
    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    # Check if the file exists to decide whether to write the header
    file_exists = os.path.isfile(csv_path)
    
    with open(csv_path, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(['Num_Samples', 'MMD', 'MMD_STD', 'FID', 'SSIM', 'SSIM_STD', 'Referred_Training'])
        writer.writerow([num_samples, mmd_mean, mmd_std, fid_score, ssim_mean, ssim_std, referred_training])


def compute_metrics(dataset1, dataset2, batch_size=1, num_workers=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Determine the number of samples to use (minimum of the two dataset sizes)
    num_samples = min(len(dataset1), len(dataset2))

    # Create subsets of the datasets with the same number of samples
    indices1 = random.sample(range(len(dataset1)), num_samples)
    indices2 = random.sample(range(len(dataset2)), num_samples)

    subset1 = Subset(dataset1, indices1)
    subset2 = Subset(dataset2, indices2)

    loader1 = DataLoader(subset1, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    loader2 = DataLoader(subset2, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    mmd = MMDMetric()
    fid = FIDMetric()
    ssim = SSIMMetric(spatial_dims=3)

    feature_extractor = DenseNet121(spatial_dims=3, in_channels=1, out_channels=1000).to(device)
    feature_extractor.eval()

    mmd_scores = []
    fid_real_features = []
    fid_fake_features = []
    ssim_scores = []

    for batch1, batch2 in zip(loader1, loader2):
        images1 = batch1['image'].to(device)
        images2 = batch2['image'].to(device)

        mmd_scores.append(mmd(images1, images2))

        with torch.no_grad():
            fid_real_features.append(get_features(images1, feature_extractor))
            fid_fake_features.append(get_features(images2, feature_extractor))

        ssim_scores.append(ssim(images1, images2))

    mmd_scores = torch.stack(mmd_scores)
    mmd_mean = mmd_scores.mean().item()
    mmd_std = mmd_scores.std().item()

    fid_real_features = torch.cat(fid_real_features, dim=0)
    fid_fake_features = torch.cat(fid_fake_features, dim=0)
    fid_score = fid(fid_real_features, fid_fake_features)

    ssim_scores = torch.cat(ssim_scores, dim=0)
    ssim_mean = ssim_scores.mean().item()
    ssim_std = ssim_scores.std().item()

    print(f"Number of samples used for comparison: {num_samples}")
    print(f"MMD Metric: {mmd_mean:.4f} ± {mmd_std:.4f}")
    print(f"FID Score: {fid_score.item():.4f}")
    print(f"SSIM Metric: {ssim_mean:.4f} ± {ssim_std:.4f}")

    return num_samples, mmd_mean, mmd_std, fid_score.item(), ssim_mean, ssim_std

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Compute metrics between real and synthetic datasets.')
    parser.add_argument('--config', default='src/config.yaml', type=str, help='Path to the configuration file.')
    parser.add_argument('--referred_training', type=str, required=True, help='Name of the folder for the referred training.')
    args = parser.parse_args()

    config = load_config(config_path=args.config)
    
    dataset1_path = config['metrics']['real_dataset']
    create_monai_dataset(
        folder_path=config['metrics']['synth_dataset'], 
        label='0', 
        extension='nii.gz', 
        transform=Compose([
            LoadImaged(keys=["image"]), 
            EnsureChannelFirstd(keys=["image"]),
            ScaleIntensityd(keys=["image"]),
        ]), 
        save_path='data/processed/synth_dataset.pkl'
    )
    dataset2_path = 'data/processed/synth_dataset.pkl'
    print(f'Computing metrics between {dataset1_path} and {dataset2_path}')
    dataset1 = load_pickled_dataset(dataset1_path)
    dataset2 = load_pickled_dataset(dataset2_path)
    
    metrics = compute_metrics(dataset1, dataset2)
    
    csv_path = os.path.join('metrics', 'evaluation_metrics.csv')
    save_metrics_to_csv(metrics, args.referred_training, csv_path)
    print(f"Metrics saved to {csv_path}")