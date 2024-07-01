import yaml
import os
import matplotlib.pyplot as plt
from datetime import datetime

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

def save_plot(fig, filename, save_path):
    os.makedirs(save_path, exist_ok=True)
    full_path = os.path.join(save_path, filename)
    fig.savefig(full_path)
    plt.close(fig)

def plot_and_save_samples(train_ds, save_path, filename):
    fig, axes = plt.subplots(1, 4, figsize=(10, 6))
    for i in range(4):
        ax = axes[i]
        ax.imshow(train_ds[i * 20]["image"][0, :, :, 15].detach().cpu(), vmin=0, vmax=1, cmap="gray")
        ax.axis("off")
    plt.tight_layout()
    save_plot(fig, filename, save_path)