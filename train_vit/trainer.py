from pathlib import Path
from tqdm import tqdm
from data import create_split_dataloaders_with_vocab
from data.image.transforms import get_train_transforms, get_val_transforms
from model_vit.builder import build_model_from_config
from utils import seed_everything
from .config import ConfigViT
import math
import sys
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR


class TrainerViT:
    """
    Builds vocab, tokenizer, dataloaders, model, optimiser, and loss func
    from a ConfigViT. Call fit() to run the training loop.

    Example:
        config = ConfigViT(freeze_encoder=False, lr=1e-5, num_epochs=5)
        trainer = TrainerViT(config, data_root="data/datasets/flickr8k")
        trainer.fit()
    """

    def __init__(
        self,
        config: ConfigViT,
        data_root,
        device=None,
        checkpoint_dir=None,
    ):
        self.config = config
        self.data_root = Path(data_root)

        if device is None:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(device)

        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

        generator = seed_everything(config.seed)
        (
            self._train_loader,
            self._val_loader,
            _,
            self._vocab,
            self._tokenizer,
        ) = create_split_dataloaders_with_vocab(
            root_dir=self.data_root,
            min_vocab_freq=config.min_vocab_freq,
            max_seq_len=config.max_seq_len,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            seed=config.seed,
            generator=generator,
            train_transform=get_train_transforms(config.image_size),
            val_transform=get_val_transforms(config.image_size),
            test_transform=get_val_transforms(config.image_size),
            max_samples=config.max_samples,
            image_col=config.image_col,
            caption_col=config.caption_col,
        )
        self._val_ds = self._val_loader.dataset
        self._model = self._build_model().to(self._device)
        self._loss_fn = nn.CrossEntropyLoss(ignore_index=self._vocab.pad_idx)
        self._optimizer = optim.AdamW(
            self._model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        total_steps = config.num_epochs * len(self._train_loader)
        warmup_steps = int(total_steps * config.warmup_ratio)
        self._scheduler = SequentialLR(
            self._optimizer,
            schedulers=[
                LinearLR(self._optimizer, start_factor=1e-8, total_iters=warmup_steps),
                CosineAnnealingLR(self._optimizer, T_max=total_steps - warmup_steps),
            ],
            milestones=[warmup_steps],
        )
        vocab_size = len(self._vocab)
        total_params = sum(p.numel() for p in self._model.parameters())
        frozen_params = sum(
            p.numel() for p in self._model.parameters() if not p.requires_grad
        )
        # Trainer Summary
        self._logger = logging.getLogger("image_caption")
        self._logger.info("=" * 20)
        self._logger.info("Training Setup")
        self._logger.info("=" * 20)
        self._logger.info(f"device={self._device}")
        self._logger.info(
            f"vocab_size={vocab_size} | log(vocab_size)={math.log(vocab_size):.4f}"
        )
        self._logger.info(
            f"total_params={total_params:,} | frozen_params={frozen_params:,}"
            f" ({100 * frozen_params / total_params:.1f}%)"
        )
        self._logger.info(f"total_steps={total_steps} | warmup_steps={warmup_steps}")

    # ==== Public Methods ====

    def fit(self, num_epochs: int | None = None) -> None:
        """
        Run the train + validate loop.

        Args:
            num_epochs: Override config.num_epochs for this run.
        """
        epochs = num_epochs if num_epochs is not None else self.config.num_epochs

        if self._checkpoint_dir is not None:
            self._checkpoint_dir.mkdir(parents=True, exist_ok=True)

        best_val_loss = float("inf")
        wait = 0
        for epoch in range(epochs):
            train_loss = self._train_one_epoch()
            val_loss = self._validate_one_epoch()

            lr = self._optimizer.param_groups[0]["lr"]
            self._logger.info(
                f"Epoch={epoch + 1}/{epochs} |"
                f" lr={lr:.2e} |"
                f" train={train_loss:.4f} |"
                f" val={val_loss:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                wait = 0
                if self._checkpoint_dir is None:
                    self._logger.info(
                        f"No checkpoint path specified, best_val_loss={best_val_loss:.4f}"
                    )
                else:
                    self.save_checkpoint(
                        self._checkpoint_dir / "best.pt", best_val_loss=best_val_loss
                    )
                    self._logger.info(
                        f"Checkpoint saved to {self._checkpoint_dir}, best_val_loss={best_val_loss:.4f}"
                    )
            else:
                wait += 1
                if wait >= self.config.patience:
                    self._logger.info(
                        f"Early stopping at epoch {epoch+1}, best_val_loss={best_val_loss:.4f}"
                    )
                    break

    def save_checkpoint(self, path: str | Path, **kwargs) -> None:
        torch.save(
            {
                "model_state_dict": self._model.state_dict(),
                "optimizer_state_dict": self._optimizer.state_dict(),
                "best_val_loss": kwargs.get("best_val_loss", float("-inf")),
                "config": self.config,
                "vocab_word2idx": self._vocab.word2idx,
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self._device)
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self._logger.info(f"Checkpoint loaded from {path}")

    # ==== Properties ====
    @property
    def model(self):
        return self._model

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def val_dataset(self):
        return self._val_ds

    # ==== Private helpers ====
    def _build_model(self):
        return build_model_from_config(
            self.config,
            vocab_size=len(self._vocab),
            pad_token_id=self._vocab.pad_idx,
        )

    def _train_one_epoch(self):
        self._model.train()
        total_loss = torch.zeros(1, device=self._device)

        for images, captions in tqdm(
            self._train_loader,
            desc="Train",
            unit="batch",
            disable=not sys.stderr.isatty(),
        ):
            images = images.to(self._device, non_blocking=True)
            captions = captions.to(self._device, non_blocking=True)

            self._optimizer.zero_grad()
            loss, _logits = self._model.compute_loss(images, captions, self._loss_fn)
            loss.backward()
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self._model.parameters(), self.config.grad_clip
                )
            self._optimizer.step()
            self._scheduler.step()

            total_loss += loss.detach()

        return (total_loss / len(self._train_loader)).item()

    @torch.no_grad()
    def _validate_one_epoch(self):
        self._model.eval()
        total_loss = torch.zeros(1, device=self._device)

        for images, captions in tqdm(
            self._val_loader, desc="Eval", unit="batch", disable=not sys.stderr.isatty()
        ):
            images = images.to(self._device, non_blocking=True)
            captions = captions.to(self._device, non_blocking=True)

            loss, _logits = self._model.compute_loss(images, captions, self._loss_fn)
            total_loss += loss.detach()

        return (total_loss / len(self._val_loader)).item()
