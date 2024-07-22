from .utils import sampling, load_config, load_model, save_as_nii
from generative.inferers import DiffusionInferer
from generative.networks.schedulers import DDPMScheduler, DDIMScheduler
import torch

device = torch.device("cuda")

config = load_config(config_path='src/config.yaml')
model = load_model(model_path='src/models/training_20240718_01_42/model_state_dict.pth', config=config, device=device)

beta_start=config['training']['beta_start']
beta_end=config['training']['beta_end']
schedule=config['training']['schedule']
num_inference_steps=config['training']['num_inference_steps']
num_train_timesteps=config['training']['num_train_timesteps']
tensor_depth = config['model']['tensor_depth']
tensor_height = config['model']['tensor_height']
tensor_width = config['model']['tensor_width']


scheduler = DDPMScheduler(num_train_timesteps, schedule=schedule, beta_start=beta_start, beta_end=beta_end)
inferer = DiffusionInferer(scheduler)

image = sampling(model, scheduler, inferer, num_inference_steps, tensor_depth, tensor_height, tensor_width, device)
save_as_nii(image, 'a.nii.gz')