import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.ndimage import zoom

def plot_nii_3d(image_path, output_dir='output', name='png_mri', height=None, width=None, depth=None):
    """
    Load a NIfTI image, plot three orthogonal views, and save as a resized image file.

    Args:
    image_path (str): Path to the .nii or .nii.gz file.
    output_dir (str): Directory to save the output image.
    name (str): Name of the output image file.
    height (int): Desired height of the output image in pixels.
    width (int): Desired width of the output image in pixels.
    depth (int): Desired depth of the output image in pixels.
    """
    # Load the image
    img = nib.load(image_path)
    data = img.get_fdata()

    print(f"Original image shape: {data.shape}")

    # Check the number of dimensions
    if len(data.shape) == 4:
        print(f"4D image detected with shape {data.shape}. Using the first volume.")
        data = data[:,:,:,0]  # Take the first volume for 4D images
    elif len(data.shape) != 3:
        raise ValueError(f"Unexpected data shape: {data.shape}. Expected 3D or 4D data.")

    # Resize the image if any of height, width, or depth is provided
    if height is not None or width is not None or depth is not None:
        original_shape = data.shape
        target_shape = [
            height if height is not None else original_shape[0],
            width if width is not None else original_shape[1],
            depth if depth is not None else original_shape[2]
        ]
        zoom_factors = [t / o for t, o in zip(target_shape, original_shape)]
        data = zoom(data, zoom_factors, order=1)
        print(f"Resized image shape: {data.shape}")

    # Get the middle slice index for each axis
    x, y, z = data.shape
    slice_x, slice_y, slice_z = x // 2, y // 2, z // 2

    # Create the plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot sagittal view
    ax1.imshow(data[slice_x, :, :], cmap="gray")
    ax1.set_title("Sagittal")
    ax1.axis('off')
    
    # Plot coronal view
    ax2.imshow(data[:, slice_y, :], cmap="gray")
    ax2.set_title("Coronal")
    ax2.axis('off')
    
    # Plot axial view
    ax3.imshow(data[:, :, slice_z], cmap="gray")
    ax3.set_title("Axial")
    ax3.axis('off')

    plt.tight_layout()

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Save the figure
    output_path = os.path.join(output_dir, f"{name}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Figure saved to {output_path}")

# Example usage:
plot_nii_3d(
    "data/external/HC/mni_brain_1_S_0213_NIFD_1_S_0213_MR_T1_mprage__br_raw_20170815200512202_8_S596018_I888872.nii.gz",
    height=84,
    width=128,
    depth=84
)