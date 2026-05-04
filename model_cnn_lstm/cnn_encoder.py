import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights, ResNet50_Weights

_BACKBONES = {
    "resnet50": (models.resnet50, ResNet50_Weights),
    "resnet18": (models.resnet18, ResNet18_Weights),
}


class CNNEncoder(nn.Module):
    def __init__(
            self,
            embed_size: int = 512,
            pretrained: bool = True,
            freeze: bool = True,
            backbone: str = "resnet50",
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"backbone must be one of {list(_BACKBONES)}, got {backbone!r}")
        ctor, weights_enum = _BACKBONES[backbone]
        resnet = ctor(weights=weights_enum.DEFAULT if pretrained else None)
        # drop FC head -> 2048 (resnet50) or 512 (resnet18) global pool feature
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)

        # project to decoder embedding dim
        self.proj = nn.Linear(resnet.fc.in_features, embed_size)
        self.relu = nn.ReLU()

        if freeze:
            for p in self.resnet.parameters():
                p.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B, 3, 224, 224] -> [B, 1, embed_size]
        features = self.resnet(images)                  # [B, C, 1, 1] (C=2048 or 512)
        features = features.view(features.size(0), -1)  # [B, C]
        features = self.proj(features)                  # [B, embed_size]
        # unsqueeze to [B, 1, D] so it matches the memory interface used by the decoder
        return self.relu(features).unsqueeze(1)
