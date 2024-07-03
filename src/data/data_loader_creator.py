import os
import zipfile
import pickle
from glob import glob
from monai.data import Dataset, DataLoader
from src.models.utils import load_config
from monai.transforms import (
    EnsureChannelFirstd,
    CenterSpatialCropd,
    Compose,
    Lambdad,
    LoadImaged,
    Resized,
    ScaleIntensityd,
)
from src.data.utils import remove_fake_channel

import random

def split_dataset(dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=None):
    """
    Split a MONAI Dataset into train, validation, and test sets.

    Args:
        dataset (monai.data.Dataset): The MONAI Dataset to split.
        train_ratio (float): Ratio of data to use for training (default: 0.7).
        val_ratio (float): Ratio of data to use for validation (default: 0.15).
        test_ratio (float): Ratio of data to use for testing (default: 0.15).
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple: (train_dataset, val_dataset, test_dataset)
    """
    if seed is not None:
        random.seed(seed)
    
    # Ensure ratios sum to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Ratios must sum to 1"

    # Get the data from the dataset
    data = dataset.data
    
    # Shuffle the data
    random.shuffle(data)
    
    # Calculate split indices
    train_split = int(len(data) * train_ratio)
    val_split = train_split + int(len(data) * val_ratio)
    
    # Split the data
    train_data = data[:train_split]
    val_data = data[train_split:val_split]
    test_data = data[val_split:]
    
    # Create new datasets
    train_dataset = Dataset(data=train_data, transform=dataset.transform)
    val_dataset = Dataset(data=val_data, transform=dataset.transform)
    test_dataset = Dataset(data=test_data, transform=dataset.transform)
    
    return train_dataset, val_dataset, test_dataset

def extractor(file_path, extension='.zip'):
    for archive_path in glob(os.path.join(file_path, f'*{extension}')):
        extracted_files = glob(os.path.join(file_path, f'*{extension}'))
        if extracted_files:
            print(f"Files with extension {extension} already exist in {file_path}. Skipping extraction.")
            continue
        
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(file_path)
        print(f"Extracted {archive_path} to {file_path}")


def create_data_list(dataset_dir, label, extension='.nii'):
    data = []
    search_pattern = os.path.join(dataset_dir, f'*{extension}')
    files_found = glob(search_pattern)
    for img_path in files_found:
        data.append({'image': img_path, 'label': label})
    return data


def create_monai_dataset(folder_path, label, extension='.nii', transform=None, save_path=None):
    data = create_data_list(folder_path, label, extension)
    dataset = Dataset(data=data, transform=transform)
    
    if save_path:
        with open(save_path, 'wb') as f:
            pickle.dump(dataset, f)
        print(f"Dataset saved to {save_path}")
    
    return dataset


def create_data_loader(monai_dataset, batch_size=1, shuffle=True, num_workers=8, persistent_workers=True):
    return DataLoader(
        dataset=monai_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=persistent_workers
    )


def load_pickled_dataset(file_path):
    with open(file_path, 'rb') as f:
        dataset = pickle.load(f)
    return dataset

def main(config_path):

    config = load_config(config_path=config_path)
    
    raw_data_dir = config['data']['raw_data_dir']
    processed_data_dir = config['data']['processed_data_dir']
    dataset_names = config['data']['dataset_names']
    label = config['data']['label']
    extension = config['data']['extension']

    tensor_depth = config['model']['tensor_depth']
    tensor_height = config['model']['tensor_height']
    tensor_width = config['model']['tensor_width']

    os.makedirs(processed_data_dir, exist_ok=True)

    extractor(file_path=raw_data_dir, extension='.zip')
    data_transform = Compose(
        [
            LoadImaged(keys=["image"]),
            Lambdad(keys="image", func=remove_fake_channel),
            EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
            ScaleIntensityd(keys=["image"]),
            CenterSpatialCropd(keys=["image"], roi_size=[160, 240, 256]),
            Resized(keys=["image"], spatial_size=(tensor_depth, tensor_height, tensor_width)),
        ]
    )

    for dataset_name in dataset_names:
        # Create and save dataset
        dataset_path = os.path.join(raw_data_dir, dataset_name)
        save_path = os.path.join(processed_data_dir, f'{dataset_name}_dataset.pkl')
        
        full_dataset = create_monai_dataset(dataset_path, label, extension, transform=data_transform, save_path=save_path)
        print(f"Created dataset for {dataset_name}")

        # Split the dataset
        train_dataset, val_dataset, test_dataset = split_dataset(full_dataset, seed=42)
        
        # You can now use these datasets or save them separately
        print(f"Dataset split: Train size: {len(train_dataset)}, Val size: {len(val_dataset)}, Test size: {len(test_dataset)}")

        # Optionally, save the split datasets
        train_save_path = os.path.join(processed_data_dir, f'{dataset_name}_train_dataset.pkl')
        val_save_path = os.path.join(processed_data_dir, f'{dataset_name}_val_dataset.pkl')
        test_save_path = os.path.join(processed_data_dir, f'{dataset_name}_test_dataset.pkl')

        with open(train_save_path, 'wb') as f:
            pickle.dump(train_dataset, f)
        with open(val_save_path, 'wb') as f:
            pickle.dump(val_dataset, f)
        with open(test_save_path, 'wb') as f:
            pickle.dump(test_dataset, f)

        print(f"Split datasets saved for {dataset_name}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Process and save MONAI dataset.')
    parser.add_argument('--config', default='src/config.yaml', type=str, required=False, help='Path to the configuration file.')

    args = parser.parse_args()
    main(args.config)