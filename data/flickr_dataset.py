from __future__ import annotations
from pathlib import Path
from typing import Any, Callable, Optional
from torch.utils.data import Dataset
from .image.image_utils import load_image, validate_image_path
import csv
import random


class FlickrDataset(Dataset):
    """
    Flickr dataset with lazy image loading and text processing interface.

    Example — Flickr8k:
        dataset = FlickrDataset(root_dir="data/datasets/flickr8k")

    Example — Flickr30k:
        dataset = FlickrDataset(
            root_dir="data/datasets/flickr30k",
            captions_file="captions.txt",
            image_dir_name="flickr30k_images",
        )
    """

    _IMAGE_COL_CANDIDATES = ("image_name", "image")
    _CAPTION_COL_CANDIDATES = ("comment", "caption")

    def __init__(
        self,
        root_dir,
        captions_file="captions.txt",
        image_dir_name="Images",
        image_col: Optional[str] = None,
        caption_col: Optional[str] = None,
        transform: Optional[Callable] = None,
        tokenizer: Optional[Any] = None,
        max_samples: Optional[int] = None,
    ):
        """Initialize FlickrDataset."""
        self.root_dir = Path(root_dir)
        self.image_dir = self.root_dir / image_dir_name
        self._image_col = image_col  # None = auto-detect from CSV header
        self._caption_col = caption_col
        self.transform = transform
        self.tokenizer = tokenizer

        # Validate paths
        if not self.root_dir.exists():
            raise ValueError(f"Root directory does not exist: {self.root_dir}")
        if not self.image_dir.exists():
            raise ValueError(f"Image directory does not exist: {self.image_dir}")

        captions_path = self.root_dir / captions_file
        if not captions_path.exists():
            raise ValueError(f"Captions file does not exist: {captions_path}")

        # Load captions and build samples list: [(image_filename, caption_text)]
        self.samples: list[tuple[str, str]] = []
        self._load_captions(captions_path, max_samples)

    def _load_captions(self, captions_path, max_samples: Optional[int] = None):
        """Load captions from a CSV file."""
        with open(captions_path, "r", encoding="utf-8") as f:
            header_line = f.readline()
            delimiter = "|" if "|" in header_line else ","
            fieldnames = [c.strip() for c in header_line.split(delimiter)]
            reader = csv.DictReader(f, fieldnames=fieldnames, delimiter=delimiter)

            image_col = self._image_col or next(
                (c for c in self._IMAGE_COL_CANDIDATES if c in fieldnames), None
            )
            if image_col is None:
                raise ValueError(
                    f"Cannot auto-detect image column in {captions_path}. "
                    f"Columns found: {fieldnames}. "
                    f"Set image_col explicitly."
                )

            caption_col = self._caption_col or next(
                (c for c in self._CAPTION_COL_CANDIDATES if c in fieldnames), None
            )
            if caption_col is None:
                raise ValueError(
                    f"Cannot auto-detect caption column in {captions_path}. "
                    f"Columns found: {fieldnames}. "
                    f"Set caption_col explicitly."
                )

            for i, row in enumerate(reader):
                if max_samples is not None and i >= max_samples:
                    break
                image_filename = row[image_col].strip()
                caption = row[caption_col].strip()
                self.samples.append((image_filename, caption))

    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Load and return image and caption at the given index.
        Returns: Tuple of (image, caption)
        """
        image_filename, caption = self.samples[idx]

        # Lazy loading: image is loaded here
        image_path = validate_image_path(self.image_dir, image_filename)
        image = load_image(image_path, convert_mode="RGB")

        # Apply image transform if provided
        if self.transform is not None:
            image = self.transform(image)

        if self.tokenizer is not None:
            caption = self.tokenizer.encode(caption)

        return image, caption

    @staticmethod
    def create_splits(
        root_dir,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
        train_transform: Optional[Callable] = None,
        val_transform: Optional[Callable] = None,
        test_transform: Optional[Callable] = None,
        **kwargs: Any,
    ) -> tuple[FlickrDataset, FlickrDataset, FlickrDataset]:
        """
        Create train/val/test splits of the dataset.
        Returns: Tuple of (train_dataset, val_dataset, test_dataset)
        Example:
            train_ds, val_ds, test_ds = FlickrDataset.create_splits(
                root_dir="data/datasets/flickr8k",
                train_transform=get_train_transforms(224),  # With augmentation
                val_transform=get_val_transforms(224),      # Without augmentation
                test_transform=get_val_transforms(224),     # Without augmentation
            )
        """

        if not abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6:
            raise ValueError("Split ratios must sum to 1.0")

        # Load full dataset once to get all samples
        full_dataset = FlickrDataset(root_dir, **kwargs)

        # Get unique image filenames (5 captions each)
        unique_images = list(dict.fromkeys(img for img, _ in full_dataset.samples))
        random.seed(seed)
        random.shuffle(unique_images)

        # Split images
        n_images = len(unique_images)
        n_train = int(n_images * train_ratio)
        n_val = int(n_images * val_ratio)

        train_images = set(unique_images[:n_train])
        val_images = set(unique_images[n_train : n_train + n_val])
        test_images = set(unique_images[n_train + n_val :])

        # Create datasets and assign filtered samples (no redundant I/O)
        split_configs = [
            (train_images, train_transform),
            (val_images, val_transform),
            (test_images, test_transform),
        ]

        datasets = []
        for split_images, split_transform in split_configs:
            dataset = FlickrDataset.__new__(FlickrDataset)
            dataset.root_dir = full_dataset.root_dir
            dataset.image_dir = full_dataset.image_dir
            dataset.transform = (
                split_transform
                if split_transform is not None
                else full_dataset.transform
            )
            dataset.tokenizer = full_dataset.tokenizer
            dataset.samples = [s for s in full_dataset.samples if s[0] in split_images]
            datasets.append(dataset)

        train_dataset, val_dataset, test_dataset = datasets

        return train_dataset, val_dataset, test_dataset
