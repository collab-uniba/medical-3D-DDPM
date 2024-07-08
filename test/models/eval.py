import pickle
import torch
from monai.data import Dataset, DataLoader
from generative.metrics import MMDMetric, FIDMetric, MultiScaleSSIMMetric, SSIMMetric
from monai.networks.nets import DenseNet121
import numpy as np
import yaml

def load_config(config_path):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def load_monai_dataset(pickle_path):
    with open(pickle_path, 'rb') as f:
        dataset = pickle.load(f)
    return dataset

def get_features(images, model):
    if images.dim() == 4:  # (B, D, H, W)
        images = images.unsqueeze(1)  # Add channel dim
    elif images.dim() == 5 and images.shape[1] != 1:  # (B, C, D, H, W) with C != 1
        images = images[:, 0:1, ...]  # Take only the first channel
    return model(images)

def compute_metrics(dataset1, dataset2, batch_size=1, num_workers=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    loader1 = DataLoader(dataset1, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    loader2 = DataLoader(dataset2, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    
    mmd = MMDMetric()
    fid = FIDMetric()
    ssim = SSIMMetric(spatial_dims=3)
    ms_ssim = MultiScaleSSIMMetric(spatial_dims=3)

    feature_extractor = DenseNet121(spatial_dims=3, in_channels=1, out_channels=1000).to(device)
    feature_extractor.eval()

    mmd_scores = []
    fid_real_features = []
    fid_fake_features = []
    ssim_scores = []
    ms_ssim_scores = []

    for batch1 in loader1:
        batch2 = next(iter(loader2))
        images1 = batch1['image'].to(device)
        images2 = batch2['image'].to(device)

        mmd_scores.append(mmd(images1, images2))

        with torch.no_grad():
            fid_real_features.append(get_features(images1, feature_extractor))
            fid_fake_features.append(get_features(images2, feature_extractor))

        ssim_scores.append(ssim(images1, images2))
        ms_ssim_scores.append(ms_ssim(images1, images2))

    mmd_scores = torch.stack(mmd_scores)
    mmd_mean = mmd_scores.mean().item()
    mmd_std = mmd_scores.std().item()

    fid_real_features = torch.cat(fid_real_features, dim=0)
    fid_fake_features = torch.cat(fid_fake_features, dim=0)
    fid_score = fid(fid_real_features, fid_fake_features)

    ssim_scores = torch.cat(ssim_scores, dim=0)
    ms_ssim_scores = torch.cat(ms_ssim_scores, dim=0)

    print(f"MMD Metric: {mmd_mean:.4f} ± {mmd_std:.4f}")
    print(f"FID Score: {fid_score.item():.4f}")
    print(f"SSIM Metric: {ssim_scores.mean():.4f} ± {ssim_scores.std():.4f}")

    # TODO: the MS-SSIM metric require to have an minimum image shape of 160
    print(f"MS-SSIM Metric: {ms_ssim_scores.mean():.4f} ± {ms_ssim_scores.std():.4f}")
    
    return mmd_mean, mmd_std, fid_score.item(), ssim_scores.mean().item(), ms_ssim_scores.mean().item()

if __name__ == "__main__":

    config = load_config(config_path='test/config.yaml')

    dataset1_path = config['dataset']['dataset_1']
    dataset2_path = config['dataset']['dataset_2']
    
    dataset1 = load_monai_dataset(dataset1_path)
    dataset2 = load_monai_dataset(dataset2_path)
    
    compute_metrics(dataset1, dataset2)
