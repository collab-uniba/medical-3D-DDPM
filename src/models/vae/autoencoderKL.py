from generative.networks.nets import AutoencoderKL 
import torch
from torch.nn import L1Loss
from generative.losses import PatchAdversarialLoss, PerceptualLoss
from generative.networks.nets import AutoencoderKL, PatchDiscriminator

def build_autoencoder_kl(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    num_channels=(32, 64, 64),
    latent_channels=3,
    num_res_blocks=1,
    norm_num_groups=16,
    attention_levels=(False, False, True),
):
    return AutoencoderKL(
    spatial_dims=spatial_dims,
    in_channels=in_channels,
    out_channels=out_channels,
    num_channels=num_channels,
    latent_channels=latent_channels,
    num_res_blocks=num_res_blocks,
    norm_num_groups=norm_num_groups,
    attention_levels=attention_levels,
)

def losses():
    l1_loss = L1Loss()
    adv_loss = PatchAdversarialLoss(criterion="least_squares")
    loss_perceptual = PerceptualLoss(spatial_dims=3, network_type="squeeze", is_fake_3d=True, fake_3d_ratio=0.2)
    #loss_perceptual.to(device)
    return l1_loss, adv_loss, loss_perceptual


def KL_loss(z_mu, z_sigma):
    kl_loss = 0.5 * torch.sum(z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1, dim=[1, 2, 3, 4])
    return torch.sum(kl_loss) / kl_loss.shape[0]


# adv_weight = 0.01
# perceptual_weight = 0.001
# kl_weight = 1e-6
#discriminator = PatchDiscriminator(spatial_dims=3, num_layers_d=3, num_channels=32, in_channels=1, out_channels=1)
#autoencoder.to(device)
#discriminator.to(device)
#optimizer_g = torch.optim.Adam(params=autoencoder.parameters(), lr=1e-4)
#optimizer_d = torch.optim.Adam(params=discriminator.parameters(), lr=1e-4)