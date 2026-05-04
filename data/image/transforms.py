from torchvision import transforms


def get_train_transforms(
    image_size=224,
    resize_size=256,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    horizontal_flip_prob=0.5,
    color_jitter_brightness=0.2,
    color_jitter_contrast=0.2,
    color_jitter_saturation=0.2,
    color_jitter_hue=0.1,
):
    """
    Get training transforms with data augmentation:
    - Random resized crop
    - Random horizontal flip
    - Color jitter
    Returns: Composed transform callable
    Example:
        transform = get_train_transforms(image_size=224)
        dataset = FlickrDataset(root_dir="data/flickr8k", transform=transform)
    """
    return transforms.Compose(
        [
            transforms.Resize((resize_size, resize_size)),
            transforms.RandomCrop((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=horizontal_flip_prob),
            transforms.ColorJitter(
                brightness=color_jitter_brightness,
                contrast=color_jitter_contrast,
                saturation=color_jitter_saturation,
                hue=color_jitter_hue,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_val_transforms(
    image_size=224,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
):
    """
    Get val/test transforms without augmentation.
    - Resize to target size
    - Convert to tensor
    - Normalization using ImageNet statistics
    Returns: Composed transform callable
    Example:
        transform = get_val_transforms(image_size=224)
        dataset = FlickrDataset(root_dir="data/flickr8k", transform=transform)
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
