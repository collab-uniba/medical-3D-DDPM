def remove_fake_channel(image):
    if image.ndim == 4 and image.shape[-1] == 1:
        # Image has a fake channel
        return image[:, :, :, 0]
    elif image.ndim == 3:
        # Image is already in the desired shape
        return image
    else:
        # Handle unexpected cases, raise an error or return the original image
        raise ValueError(f"Unexpected image shape: {image.shape}")
