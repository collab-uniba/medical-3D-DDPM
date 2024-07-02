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
    batch_size = config['data']['batch_size']
    shuffle = config['data']['shuffle']
    num_workers = config['data']['num_workers']
    persistent_workers = config['data']['persistent_workers']
    extension = config['data']['extension']

    os.makedirs(processed_data_dir, exist_ok=True)

    extractor(file_path=raw_data_dir, extension='.zip')
    data_transform = Compose(
        [
            LoadImaged(keys=["image"]),
            Lambdad(keys="image", func=lambda x: x[:, :, :, 0]),
            EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
            ScaleIntensityd(keys=["image"]),
            CenterSpatialCropd(keys=["image"], roi_size=[160, 240, 256]),
            Resized(keys=["image"], spatial_size=(32, 40, 32)),
        ]
    )

    for dataset_name in dataset_names:
        # Create and save dataset
        dataset_path = os.path.join(raw_data_dir, dataset_name)
        save_path = os.path.join(processed_data_dir, f'{dataset_name}_dataset.pkl')
        
        create_monai_dataset(dataset_path, label, extension, transform=data_transform, save_path=save_path)
        print(f"Created dataset for {dataset_name}")
        
        # # Load the saved dataset
        # loaded_dataset = load_pickled_dataset(save_path)
        # datasets[dataset_name] = loaded_dataset
        
        # # Create DataLoader
        # dataloader = create_data_loader(loaded_dataset, batch_size, shuffle, num_workers, persistent_workers)
        # dataloaders[dataset_name] = dataloader
        
        # print(f"Created DataLoader for {dataset_name}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Process and save MONAI dataset.')
    parser.add_argument('--config', default='src/config.yaml', type=str, required=False, help='Path to the configuration file.')

    args = parser.parse_args()
    main(args.config)