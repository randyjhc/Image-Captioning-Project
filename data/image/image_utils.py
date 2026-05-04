from pathlib import Path
from PIL import Image


def load_image(image_path, convert_mode="RGB"):
    """
    Lazily load an image from disk.
    Returns: PIL Image object
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path)
    if convert_mode:
        image = image.convert(convert_mode)
    return image


def validate_image_path(image_dir, image_filename):
    """
    Validate and construct full image path.
    Returns: Full path to the image as Path object
    """
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise ValueError(f"Image directory does not exist: {image_dir}")

    return image_dir / image_filename
