from __future__ import annotations
from pathlib import Path
from typing import Optional
from data.text.vocabulary import CaptionTokenizer, Vocabulary
from model_vit.builder import build_model_from_config
from train_vit.config import ConfigViT
from .model import ImageCaptioningModel
import csv
import logging
import torch


class GeneratorViT:
    """Use the ImageCaptioningModel to perform greedy caption generation."""

    def __init__(
        self,
        model: ImageCaptioningModel,
        tokenizer: CaptionTokenizer,
        config: Optional[ConfigViT] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.logger = logging.getLogger("image_caption")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path,
        data_root,
    ):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config: ConfigViT = ckpt["config"]

        if "vocab_word2idx" in ckpt:
            vocab = Vocabulary()
            vocab.word2idx = ckpt["vocab_word2idx"]
            vocab.idx2word = {v: k for k, v in vocab.word2idx.items()}
        else:
            data_root = Path(data_root)
            with open(data_root / "captions.txt", encoding="utf-8") as f:
                all_captions = [row["caption"] for row in csv.DictReader(f)]
            vocab = Vocabulary.build_from_captions(
                all_captions, min_freq=config.min_vocab_freq
            )
        tokenizer = CaptionTokenizer(vocab, max_seq_len=config.max_seq_len)

        model = build_model_from_config(
            config,
            vocab_size=len(vocab),
            pad_token_id=vocab.pad_idx,
            pretrained=False,
            freeze=False,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        logger = logging.getLogger("image_caption")
        best_val_loss = ckpt.get("best_val_loss", "N/A")
        logger.info(
            f"Checkpoint loaded from {checkpoint_path}, best_val_loss={best_val_loss:.4f}"
        )
        return cls(model, tokenizer, config=config)

    @torch.inference_mode()
    def generate_ids(
        self,
        images: torch.Tensor,
        max_len: int = 30,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Greedy decoding. Returns raw token id tensor.
        Args:
            images: [B, 3, H, W]
            max_len: Maximum number of tokens to generate
            memory_key_padding_mask: Optional [B, N] mask for encoder tokens
        Returns:
            generated_ids: [B, <= max_len]
        """
        sos_token_id = self.tokenizer.vocab.sos_idx
        eos_token_id = self.tokenizer.vocab.eos_idx

        self.model.eval()

        if images.dim() == 3:
            images = images.unsqueeze(0)

        memory = self.model.encoder(images)  # [B, N, D]
        batch_size = images.size(0)

        generated = torch.full(
            (batch_size, 1),
            fill_value=sos_token_id,
            dtype=torch.long,
            device=images.device,
        )

        for _ in range(max_len - 1):
            # [B, cur_len, vocab_size]
            logits = self.model.decoder(
                input_ids=generated,
                memory=memory,
                memory_key_padding_mask=memory_key_padding_mask,
            )

            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [B, 1]
            generated = torch.cat([generated, next_token], dim=1)

            if torch.all(next_token.squeeze(1) == eos_token_id):
                break

        return generated

    def generate_caption(
        self,
        images: torch.Tensor,
        max_len=30,
        skip_special=True,
    ):
        """
        Generate caption strings for a batch of images.
        Args:
            images: [B, 3, H, W]
            max_len: Maximum number of tokens to generate.
            skip_special: If True, omit special tokens (<SOS>, <EOS>, <PAD>) from output.
        Returns:
            List of decoded caption strings, one per image in batch.
        """
        generated = self.generate_ids(images, max_len=max_len)
        return [
            self.tokenizer.vocab.decode(row.tolist(), skip_special=skip_special)
            for row in generated
        ]
