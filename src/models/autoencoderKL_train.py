import torch
from tqdm import tqdm
import mlflow
import torch
from src.models.vae.autoencoderKL import build_autoencoder_kl, KL_loss, losses
from src.data.data_loader_creator import create_data_loader,load_pickled_dataset
from src.models.utils import load_config, get_save_path, flatten_dict
import mlflow
import mlflow.pytorch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from datetime import datetime
from generative.networks.nets import PatchDiscriminator
import os

kwargs = [
            DistributedDataParallelKwargs(find_unused_parameters=True),
        ]
accelerator = Accelerator(kwargs_handlers=kwargs, mixed_precision="fp16")
device = accelerator.device

set_seed(42)


def training(autoencoder, discriminator, train_loader, optimizer_g, optimizer_d, n_epochs, adv_weight, kl_weight, perceptual_weight, save_path):
    autoencoder_warm_up_n_epochs = 5
    l1_loss, adv_loss, loss_perceptual = losses()
    loss_perceptual.to(device)

    autoencoder, discriminator, train_loader, optimizer_g, optimizer_d = accelerator.prepare(
        autoencoder, discriminator, train_loader, optimizer_g, optimizer_d
    )

    for epoch in range(n_epochs):
        autoencoder.train()
        discriminator.train()
        epoch_recon_loss = 0
        epoch_gen_loss = 0
        epoch_disc_loss = 0
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=110)
        progress_bar.set_description(f"Epoch {epoch}")

        for step, batch in progress_bar:
            images = batch["image"].to(device)

            # Generator part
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

            accelerator.backward(loss_g)
            accelerator.clip_grad_norm_(autoencoder.parameters(), max_norm=1.0)
            optimizer_g.step()

            # Discriminator part
            if epoch > autoencoder_warm_up_n_epochs:
                optimizer_d.zero_grad(set_to_none=True)
                logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
                loss_d_fake = adv_loss(logits_fake, target_is_real=False, for_discriminator=True)
                logits_real = discriminator(images.contiguous().detach())[-1]
                loss_d_real = adv_loss(logits_real, target_is_real=True, for_discriminator=True)
                discriminator_loss = (loss_d_fake + loss_d_real) * 0.5

                loss_d = adv_weight * discriminator_loss

                accelerator.backward(loss_d)
                accelerator.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
                optimizer_d.step()

            # Gather losses
            recons_loss = accelerator.gather(recons_loss).mean()
            kl_loss = accelerator.gather(kl_loss).mean()
            p_loss = accelerator.gather(p_loss).mean()

            epoch_recon_loss += recons_loss.item()
            if epoch > autoencoder_warm_up_n_epochs:
                generator_loss = accelerator.gather(generator_loss).mean()
                discriminator_loss = accelerator.gather(discriminator_loss).mean()
                epoch_gen_loss += generator_loss.item()
                epoch_disc_loss += discriminator_loss.item()

            progress_bar.set_postfix(
                {
                    "recons_loss": epoch_recon_loss / (step + 1),
                    "gen_loss": epoch_gen_loss / (step + 1),
                    "disc_loss": epoch_disc_loss / (step + 1),
                }
            )

        # Log metrics
        if accelerator.is_local_main_process:
            mlflow.log_metric("recons_loss", epoch_recon_loss / len(train_loader), step=epoch)
            mlflow.log_metric("kl_loss", kl_loss.item(), step=epoch)
            mlflow.log_metric("perceptual_loss", p_loss.item(), step=epoch)
            if epoch > autoencoder_warm_up_n_epochs:
                mlflow.log_metric("generator_loss", epoch_gen_loss / len(train_loader), step=epoch)
                mlflow.log_metric("discriminator_loss", epoch_disc_loss / len(train_loader), step=epoch)

    # Save the model
    if accelerator.is_local_main_process:
        unwrapped_model = accelerator.unwrap_model(autoencoder)
        torch.save(unwrapped_model.state_dict(), os.path.join(save_path, "autoencoderKL.pth"))
        mlflow.log_artifact(os.path.join(save_path, "autoencoderKL.pth"), "model")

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
        adv_weight = config['loss']['adv_weight']
        perceptual_weight = config['loss']['perceptual_weight']
        kl_weight = config['loss']['kl_weight']

        num_layers_d = config['model']['num_layers_d']
        spatial_dims= config['model']['spatial_dims']
        in_channels=config['model']['in_channels']
        out_channels=config['model']['out_channels']
        num_channels=config['model']['num_channels']
        latent_channels=config['model']['latent_channels']
        num_res_blocks=config['model']['num_res_blocks']
        norm_num_groups=config['model']['norm_num_groups']
        attention_levels=config['model']['attention_levels']

        batch_size = config['data']['batch_size']
        shuffle_train = config['data']['shuffle']
        num_workers = config['data']['num_workers']
        persistent_workers = config['data']['persistent_workers']

        n_epochs = config['training']['n_epochs']
        training_dataset_path=config['training']['training_dataset_path']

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

        train_loader = create_data_loader(train_ds, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers, persistent_workers=persistent_workers)

        discriminator = PatchDiscriminator(spatial_dims, num_layers_d, num_channels, in_channels, out_channels)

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
    parser.add_argument('--config', default='src/vae_config.yaml', type=str, required=False, help='Path to the config.yaml file')
    args = parser.parse_args()
    main(config_path=args.config)
