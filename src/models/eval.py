import argparse
import random
import torch
import csv
import os
from monai.data import DataLoader
from generative.metrics import MMDMetric, FIDMetric, MultiScaleSSIMMetric
from monai.networks.nets import DenseNet121
import yaml
from src.data.data_loader_creator import load_pickled_dataset
from torch.utils.data import Subset
from monai.networks.nets import get_pretrained_resnet_medicalnet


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


def compute_mmd(loader1, loader2, device):
    mmd = MMDMetric()
    mmd_scores = []

    for batch1, batch2 in zip(loader1, loader2):
        images1 = batch1['image'].to(device)
        images2 = batch2['image'].to(device)
        mmd_scores.append(mmd(images1, images2))

    mmd_scores = torch.stack(mmd_scores)
    mmd_mean = mmd_scores.mean().item()
    mmd_std = mmd_scores.std().item()

    return mmd_mean, mmd_std


from monai.networks.nets import resnet50
from monai.networks.nets import get_pretrained_resnet_medicalnet

def compute_fid(loader1, loader2, device):
    fid = FIDMetric()
    
    # Get pretrained weights
    pretrained_weights = get_pretrained_resnet_medicalnet(50, device=device)
    
    # Create a 3D ResNet50 model
    feature_extractor = resnet50(spatial_dims=3, n_input_channels=1, num_classes=1000)
    
    # Load the pretrained weights
    feature_extractor.load_state_dict(pretrained_weights, strict=False)
    
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()

    fid_real_features = []
    fid_fake_features = []

    with torch.no_grad():
        for batch1, batch2 in zip(loader1, loader2):
            images1 = batch1['image'].to(device)
            images2 = batch2['image'].to(device)
            fid_real_features.append(feature_extractor(images1))
            fid_fake_features.append(feature_extractor(images2))

    fid_real_features = torch.cat(fid_real_features, dim=0)
    fid_fake_features = torch.cat(fid_fake_features, dim=0)
    fid_score = fid(fid_real_features, fid_fake_features)

    return fid_score.item()

def compute_ms_ssim(loader, device):
    ms_ssim = MultiScaleSSIMMetric(
        spatial_dims=3,
        data_range=1.0,
        kernel_size=7,
        kernel_sigma=1.0,
        weights=(0.33, 0.33, 0.34),
    )
    
    all_images = []
    for batch in loader:
        images = batch['image'].to(device)
        all_images.append(images)
    
    all_images = torch.cat(all_images, dim=0)
    ms_ssim_scores = []
    
    for i in range(all_images.shape[0]):
        for j in range(i+1, all_images.shape[0]):
            img1 = all_images[i:i+1]
            img2 = all_images[j:j+1]
            score = ms_ssim(img1, img2)
            ms_ssim_scores.append(score)
    
    ms_ssim_scores = torch.stack(ms_ssim_scores)
    ms_ssim_mean = ms_ssim_scores.mean().item()
    ms_ssim_std = ms_ssim_scores.std().item()
    
    print(f"MS-SSIM Metric: {ms_ssim_mean:.4f} ± {ms_ssim_std:.4f}")
    
    return ms_ssim_mean, ms_ssim_std


def compute_metrics(dataset1, dataset2, batch_size=1, num_workers=1, output_dir='output'):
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

    # Compute MMD
    mmd_mean, mmd_std = compute_mmd(loader1, loader2, device)
    print(f"MMD Metric: {mmd_mean:.4f} ± {mmd_std:.4f}")

    # Compute FID
    fid_score = compute_fid(loader1, loader2, device)
    print(f"FID Metric: {fid_score:.4f}")

    # Compute MS-SSIM for both datasets
    ms_ssim_mean1, ms_ssim_std1 = compute_ms_ssim(loader1, device)
    ms_ssim_mean2, ms_ssim_std2 = compute_ms_ssim(loader2, device)

    # Prepare results for CSV
    results = {
        'num_samples': num_samples,
        'mmd_mean': mmd_mean,
        'mmd_std': mmd_std,
        'fid_score': fid_score,
        'ms_ssim_mean_dataset1': ms_ssim_mean1,
        'ms_ssim_std_dataset1': ms_ssim_std1,
        'ms_ssim_mean_dataset2': ms_ssim_mean2,
        'ms_ssim_std_dataset2': ms_ssim_std2
    }

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Save results to CSV
    csv_path = os.path.join(output_dir, 'metrics_results.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=results.keys())
        writer.writeheader()
        writer.writerow(results)

    print(f"Results saved to {csv_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Compute metrics between real and synthetic datasets.')
    parser.add_argument('--config', default='src/config.yaml', type=str, help='Path to the configuration file.')
    parser.add_argument('--referred_training', type=str, required=True, help='Name of the folder for the referred training.')
    args = parser.parse_args()

    config = load_config(config_path=args.config)
    
    real_dataset_path = config['metrics']['real_dataset']
    synthetic_dataset_path = config['metrics']['synth_dataset']

    real_dataset = load_pickled_dataset(real_dataset_path)
    synthetic_dataset = load_pickled_dataset(synthetic_dataset_path)

    metrics = compute_metrics(real_dataset, real_dataset)
