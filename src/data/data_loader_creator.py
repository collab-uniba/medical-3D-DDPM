import os
import glob
from monai.data import Dataset

def create_data_list(dataset_dir, label, extension='.nii.gz'):
    data = []

    for img_path in glob(os.path.join(dataset_dir, f'*{extension}')):
        data.append({'img': img_path, 'label': label})

    return data

def create_monai_dataset(folder_path, data, label, extension='.nii.gz', transform=None):
    data = create_data_list(folder_path, label, extension)
    return Dataset(data=data, transform=transform)