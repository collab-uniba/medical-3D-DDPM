def remove_fake_channel(image):
    return image[:, :, :, 0]
