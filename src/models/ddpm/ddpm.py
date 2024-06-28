from generative.networks.nets import DiffusionModelUNet

def build_diffusion_model(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    num_channels=[256, 256, 512],
    attention_levels=[False, False, True],
    num_head_channels=[0, 0, 512],
    num_res_blocks=2,
):
    return DiffusionModelUNet(
    spatial_dims=spatial_dims,
    in_channels=in_channels,
    out_channels=out_channels,
    num_channels=num_channels,
    attention_levels=attention_levels,
    num_head_channels=num_head_channels,
    num_res_blocks=num_res_blocks,
)