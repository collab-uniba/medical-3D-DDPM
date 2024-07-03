import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_nii_3d(image_path, output_dir='output'):
    """
    Load a NIfTI image, plot three orthogonal views, and save as an image file.

    Args:
    image_path (str): Path to the .nii or .nii.gz file.
    output_dir (str): Directory to save the output image.
    """
    # Load the image
    img = nib.load(image_path)
    data = img.get_fdata()

    print(f"Image shape: {data.shape}")

    # Check the number of dimensions
    if len(data.shape) == 4:
        print(f"4D image detected with shape {data.shape}. Using the first volume.")
        data = data[:,:,:,0]  # Take the first volume for 4D images
    elif len(data.shape) != 3:
        raise ValueError(f"Unexpected data shape: {data.shape}. Expected 3D or 4D data.")

    # Get the middle slice index for each axis
    x, y, z = data.shape
    slice_x, slice_y, slice_z = x // 2, y // 2, z // 2

    # Create the plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot sagittal view
    ax1.imshow(np.rot90(data[slice_x, :, :]), cmap="gray")
    ax1.set_title("Sagittal")
    ax1.axis('off')
    
    # Plot coronal view
    ax2.imshow(np.rot90(data[:, slice_y, :]), cmap="gray")
    ax2.set_title("Coronal")
    ax2.axis('off')
    
    # Plot axial view
    ax3.imshow(np.rot90(data[:, :, slice_z]), cmap="gray")
    ax3.set_title("Axial")
    ax3.axis('off')

    plt.tight_layout()

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Save the figure
    output_path = os.path.join(output_dir, 'nii_3d_view.png')
    plt.savefig(output_path)
    plt.close(fig)
    print(f"Figure saved to {output_path}")

# Example usage:
plot_nii_3d("data/raw/HC_T1/NIFD_1_S_0302_MR_t1_mprage__br_raw_20170628142407176_107_S576591_I865977.nii")