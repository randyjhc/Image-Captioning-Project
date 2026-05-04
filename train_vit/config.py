from __future__ import annotations
import logging
from dataclasses import dataclass, fields


@dataclass
class ConfigViT:
    # ==== Paths ====
    data_root: str = "data/datasets/flickr8k"
    checkpoint_dir: str = "checkpoints/vit"
    log_file: str | None = None  # "logs/train.log" or None = terminal
    # Images to caption in generation mode
    image_paths: tuple[str, ...] = (
        "data/datasets/flickr8k/Images/1003163366_44323f5815.jpg",
        "data/datasets/flickr8k/Images/1007129816_e794419615.jpg",
        "data/datasets/flickr8k/Images/1019077836_6fc9b15408.jpg",
        "data/datasets/flickr8k/Images/1022454428_b6b660a67b.jpg",
        "data/datasets/flickr8k/Images/103195344_5d2dc613a3.jpg",
    )
    # ==== Data, DataLoader ====
    image_size: int = 224
    image_col: str | None = None  # None = auto-detect from CSV header
    caption_col: str | None = None  # None = auto-detect from CSV header
    min_vocab_freq: int = 1
    max_seq_len: int = 34  # CaptionTokenizer fixed output length (covers most Flickr8k)
    max_samples: int | None = 500  # None = full dataset
    batch_size: int = 32
    num_workers: int = 0
    # ==== Encoder (ViT) ====
    # Supported variants (all 224px input, timm model names):
    #   "vit_base_patch16_224"   86M params  (default)
    #   "vit_large_patch16_224" 307M params
    #   "vit_huge_patch14_224"  632M params
    vit_model_name: str = "vit_base_patch16_224"
    freeze_encoder: bool = True  # False = full finetuning
    # ==== Decoder ====
    decoder_dim: int = 512
    nhead: int = 8
    num_layers: int = 6
    dim_feedforward: int = 2048
    dropout: float = 0.1
    max_caption_len: int = 128  # Decoder max_len
    # ==== Training ====
    lr: float = 1e-4
    weight_decay: float = 0.01
    eta_min: float = 0.0
    warmup_ratio: float = 0.05
    num_epochs: int = 2
    seed: int = 42
    grad_clip: float = 1.0  # Max norm for gradient clipping; 0 disables
    patience: int = 10

    @classmethod
    def from_dict(cls, d: dict) -> ConfigViT:
        """Construct ConfigViT from a dict, ignoring unrecognized keys."""
        logger = logging.getLogger("image_caption")
        known = {f.name for f in fields(cls)}
        unknown = d.keys() - known
        if unknown:
            logger.warning("Unrecognized config keys ignored: %s", sorted(unknown))
        return cls(**{k: v for k, v in d.items() if k in known})
