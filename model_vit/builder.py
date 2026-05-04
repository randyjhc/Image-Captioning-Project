from model_vit.decoder import CaptionDecoder
from model_vit.model import ImageCaptioningModel
from model_vit.vit_encoder import ViTEncoder
from typing import Optional


def build_model_from_config(
    config,
    vocab_size,
    pad_token_id,
    pretrained=True,
    freeze: Optional[bool] = None,
):
    """Construct an ImageCaptioningModel from a ConfigViT.
    Returns: Initialized ImageCaptioningModel (without weights).
    """
    encoder = ViTEncoder(
        model_name=config.vit_model_name,
        pretrained=pretrained,
        decoder_dim=config.decoder_dim,
        freeze=config.freeze_encoder if freeze is None else freeze,
    )
    decoder = CaptionDecoder(
        vocab_size=vocab_size,
        d_model=config.decoder_dim,
        nhead=config.nhead,
        num_layers=config.num_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
        max_len=config.max_caption_len,
        pad_token_id=pad_token_id,
    )
    return ImageCaptioningModel(
        encoder=encoder,
        decoder=decoder,
        pad_token_id=pad_token_id,
    )
