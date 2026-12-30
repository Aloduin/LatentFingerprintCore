"""Configurable deep embedding backbone for fingerprint / palmprint metric learning."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeMPooling(nn.Module):
    """Generalized Mean Pooling (proven effective for fine-grained biometric retrieval)."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        return F.avg_pool2d(x.clamp(min=self.eps).pow(p), (x.size(-2), x.size(-1))).pow(1.0 / p)


class FingerprintEmbeddingNet(nn.Module):
    """Backbone + GeM/Avg Pool + projection + optional BNNeck -> L2-normalized embedding."""

    def __init__(
        self,
        backbone: str = "resnet34",
        pretrained: bool = True,
        embedding_dim: int = 256,
        pooling: str = "gem",
        use_bnneck: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        feat_dim = self.backbone.num_features
        self.pooling = GeMPooling() if pooling == "gem" else nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.proj = nn.Linear(feat_dim, embedding_dim, bias=not use_bnneck)
        self.bnneck = nn.BatchNorm1d(embedding_dim) if use_bnneck else nn.Identity()
        if use_bnneck:
            nn.init.constant_(self.bnneck.weight, 1.0)
            nn.init.constant_(self.bnneck.bias, 0.0)
            self.bnneck.bias.requires_grad_(False)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        if feat.ndim == 4:
            feat = self.pooling(feat).flatten(1)
        elif feat.ndim == 3:
            # Handle ViT / token backbones cleanly
            feat = feat[:, 0]
        feat = self.dropout(feat)
        emb = self.bnneck(self.proj(feat))
        if normalize:
            emb = F.normalize(emb, p=2, dim=1)
        return emb
