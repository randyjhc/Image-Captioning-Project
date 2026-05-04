from pathlib import Path
from typing import Any, Callable, Optional
from torch.utils.data import DataLoader
from .flickr_dataset import FlickrDataset
from .text.vocabulary import CaptionTokenizer, Vocabulary
import torch


def collate_fn_with_padding(pad_token_id=0):
    """
    Padding and tokenized captions.
    Returns: Collate function that pads captions to max length in batch
    """

    def collate(batch):
        # Direct unpacking to avoid intermediate tuple creation
        images = [img for img, _ in batch]
        captions = [cap for _, cap in batch]

        # Stack images
        if isinstance(images[0], torch.Tensor):
            images = torch.stack(images, dim=0)

        # Pad captions to max length in batch
        if isinstance(captions[0], (list, torch.Tensor)):
            caption_tensors = [
                torch.tensor(c) if isinstance(c, list) else c for c in captions
            ]

            # Find max length in batch
            max_len = max(len(c) for c in caption_tensors)
            batch_size = len(caption_tensors)

            # Pre-allocate padded tensor
            padded = torch.full(
                (batch_size, max_len), pad_token_id, dtype=caption_tensors[0].dtype
            )
            for i, c in enumerate(caption_tensors):
                padded[i, : len(c)] = c

            captions = padded

        return images, captions

    return collate


def create_split_dataloaders_with_vocab(
    root_dir: str | Path,
    min_vocab_freq=1,
    max_seq_len=34,
    batch_size=32,
    num_workers=4,
    seed=42,
    generator: Optional[torch.Generator] = None,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
    test_transform: Optional[Callable] = None,
    **dataset_kwargs: Any,
):
    """
    Create train/val/test DataLoaders with a vocabulary built from training data only.
    Returns: (train_loader, val_loader, test_loader, vocab, tokenizer)
    """
    # Create splits WITHOUT tokenizer
    train_ds, val_ds, test_ds = FlickrDataset.create_splits(
        root_dir=root_dir,
        seed=seed,
        train_transform=train_transform,
        val_transform=val_transform,
        test_transform=test_transform,
        **dataset_kwargs,
    )

    # Build vocab from training captions
    train_captions = [caption for _, caption in train_ds.samples]
    vocab = Vocabulary.build_from_captions(train_captions, min_freq=min_vocab_freq)
    tokenizer = CaptionTokenizer(vocab, max_seq_len=max_seq_len)

    # Assign tokenizer to all splits
    for ds in (train_ds, val_ds, test_ds):
        ds.tokenizer = tokenizer

    # Create dataloaders
    collate = collate_fn_with_padding(pad_token_id=vocab.pad_idx)
    loader_kwargs: dict[str, Any] = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(
        train_ds, shuffle=True, generator=generator, **loader_kwargs
    )
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader, vocab, tokenizer
