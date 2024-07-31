import torch
from tqdm import tqdm
import mlflow
import torch
from generative.inferers import DiffusionInferer
from generative.networks.schedulers import DDPMScheduler
from src.models.vae.autoencoderKL import build_autoencoder_kl, KL_loss, losses
from src.data.data_loader_creator import create_data_loader,load_pickled_dataset
from src.models.utils import load_config, get_save_path, flatten_dict
import mlflow
import mlflow.pytorch
from accelerate import Accelerator, DistributedDataParallelKwargs, GradScalerKwargs
from accelerate.utils import set_seed
from datetime import datetime
from generative.networks.nets import PatchDiscriminator

kwargs = [
            DistributedDataParallelKwargs(find_unused_parameters=True),
        ]
accelerator = Accelerator(kwargs_handlers=kwargs, mixed_precision="fp16")
device = accelerator.device

set_seed(42)


def training(autoencoder, discriminator, train_loader, optimizer_g, optimizer_d, n_epochs, adv_weight, kl_weight, perceptual_weight, save_path):

    autoencoder_warm_up_n_epochs = 5
    epoch_recon_loss_list = []
    epoch_gen_loss_list = []
    epoch_disc_loss_list = []
    l1_loss, adv_loss, loss_perceptual = losses()
    loss_perceptual.to(device)

    for epoch in range(n_epochs):
        autoencoder.train()
        discriminator.train()
        epoch_loss = 0
        gen_epoch_loss = 0
        disc_epoch_loss = 0
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=110)
        progress_bar.set_description(f"Epoch {epoch}")
        for step, batch in progress_bar:
            images = batch["image"].to(device)  # choose only one of Brats channels

            optimizer_g.zero_grad(set_to_none=True)
            reconstruction, z_mu, z_sigma = autoencoder(images)
            kl_loss = KL_loss(z_mu, z_sigma)

            recons_loss = l1_loss(reconstruction.float(), images.float())
            p_loss = loss_perceptual(reconstruction.float(), images.float())
            loss_g = recons_loss + kl_weight * kl_loss + perceptual_weight * p_loss

            if epoch > autoencoder_warm_up_n_epochs:
                logits_fake = discriminator(reconstruction.contiguous().float())[-1]
                generator_loss = adv_loss(logits_fake, target_is_real=True, for_discriminator=False)
                loss_g += adv_weight * generator_loss

            loss_g.backward()
            optimizer_g.step()

            if epoch > autoencoder_warm_up_n_epochs:
                # Discriminator part
                optimizer_d.zero_grad(set_to_none=True)
                logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
                loss_d_fake = adv_loss(logits_fake, target_is_real=False, for_discriminator=True)
                logits_real = discriminator(images.contiguous().detach())[-1]
                loss_d_real = adv_loss(logits_real, target_is_real=True, for_discriminator=True)
                discriminator_loss = (loss_d_fake + loss_d_real) * 0.5

                loss_d = adv_weight * discriminator_loss

                loss_d.backward()
                optimizer_d.step()

            epoch_loss += recons_loss.item()
            if epoch > autoencoder_warm_up_n_epochs:
                gen_epoch_loss += generator_loss.item()
                disc_epoch_loss += discriminator_loss.item()

            progress_bar.set_postfix(
                {
                    "recons_loss": epoch_loss / (step + 1),
                    "gen_loss": gen_epoch_loss / (step + 1),
                    "disc_loss": disc_epoch_loss / (step + 1),
                }
            )
        epoch_recon_loss_list.append(epoch_loss / (step + 1))
        epoch_gen_loss_list.append(gen_epoch_loss / (step + 1))
        epoch_disc_loss_list.append(disc_epoch_loss / (step + 1))

    del discriminator
    del loss_perceptual
    torch.cuda.empty_cache()

def create_mlflow_experiment(experiment_name):
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(experiment_name)
    mlflow.set_experiment(experiment_name)

def main(config_path):

    current_time = datetime.now().strftime("%Y%m%d_%H_%M")
    experiment_name = f"training_VAE_{current_time}"

    if accelerator.is_main_process:
        create_mlflow_experiment(experiment_name)

    accelerator.wait_for_everyone()

    with mlflow.start_run(run_name=experiment_name):
        config = load_config(config_path=config_path)
        save_path = get_save_path()


        #TODO: import configs for VAE-KL
        adv_weight = 0.01
        perceptual_weight = 0.001
        kl_weight = 1e-6
        num_layers_d = 3

        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        num_channels=(32, 64, 64),
        latent_channels=3,
        num_res_blocks=1,
        norm_num_groups=16,
        attention_levels=(False, False, True),

        n_epochs = 100
        batch_size = config['data']['batch_size']
        shuffle_train = config['data']['shuffle']
        num_workers = config['data']['num_workers']
        persistent_workers = config['data']['persistent_workers']

        training_dataset_path=config['training']['training_dataset_path']
        validation_dataset_path=config['training']['validation_dataset_path']

        autoencoder = build_autoencoder_kl(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            num_channels=num_channels,
            latent_channels=latent_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            attention_levels=attention_levels,
        )

        train_ds = load_pickled_dataset(training_dataset_path)
        val_ds = load_pickled_dataset(validation_dataset_path)

        train_loader = create_data_loader(train_ds, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers, persistent_workers=persistent_workers)
        val_loader = create_data_loader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=persistent_workers)


        discriminator = PatchDiscriminator(spatial_dims, num_layers_d, num_channels, in_channels, out_channels)
        autoencoder.to(device)
        discriminator.to(device)
        optimizer_g = torch.optim.Adam(params=autoencoder.parameters(), lr=1e-4)
        optimizer_d = torch.optim.Adam(params=discriminator.parameters(), lr=1e-4)

        flat_config = flatten_dict(config)

        if accelerator.is_local_main_process:
            mlflow.log_params(flat_config)

        # Starting the training
        training(autoencoder, discriminator, train_loader, optimizer_g, optimizer_d, n_epochs, adv_weight, kl_weight, perceptual_weight, save_path)
        

    if accelerator.is_local_main_process:
        mlflow.end_run()

if __name__ == '__main__':
    import argparse
    torch.cuda.empty_cache()
    parser = argparse.ArgumentParser(description="Train a VAE model.")
    parser.add_argument('--config', default='src/config.yaml', type=str, required=False, help='Path to the config.yaml file')
    args = parser.parse_args()
    main(config_path=args.config)
