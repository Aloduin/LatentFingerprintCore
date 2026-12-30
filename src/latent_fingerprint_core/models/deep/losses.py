"""Metric learning losses: ArcFace, CosFace, Sub-center ArcFace, and Supervised Contrastive."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        scale: float = 30.0,
        margin: float = 0.35,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings.float(), p=2, dim=1)
        w = F.normalize(self.weight.float(), p=2, dim=1)
        cosine = F.linear(emb, w).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt((1.0 - cosine * cosine).clamp(min=1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = F.one_hot(labels, num_classes=w.size(0)).float()
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale
        return self.ce(logits, labels)


class CosFaceLoss(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        scale: float = 30.0,
        margin: float = 0.25,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings.float(), p=2, dim=1)
        w = F.normalize(self.weight.float(), p=2, dim=1)
        cosine = F.linear(emb, w).clamp(-1.0, 1.0)
        one_hot = F.one_hot(labels, num_classes=w.size(0)).float()
        logits = (cosine - one_hot * self.margin) * self.scale
        return self.ce(logits, labels)


class SubCenterArcFaceLoss(nn.Module):
    """ArcFace with K sub-centers per class (handles severe distortion/alteration modes)."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        sub_centers: int = 3,
        scale: float = 30.0,
        margin: float = 0.35,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.k = sub_centers
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes * sub_centers, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings.float(), p=2, dim=1)
        w = F.normalize(self.weight.float(), p=2, dim=1)
        cosine_all = F.linear(emb, w).view(emb.size(0), self.num_classes, self.k)
        cosine, _ = cosine_all.max(dim=2)
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt((1.0 - cosine * cosine).clamp(min=1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale
        return self.ce(logits, labels)


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (works well with PK-sampled batches)."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings.float(), p=2, dim=1)
        sim = (emb @ emb.T) / self.temperature
        bsz = emb.size(0)
        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
        eye = torch.eye(bsz, dtype=torch.bool, device=emb.device)
        pos_mask = labels_eq & (~eye)
        logits_mask = ~eye

        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim = sim - sim_max.detach()
        exp_sim = torch.exp(sim) * logits_mask.float()
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = pos_mask.sum(dim=1)
        valid = pos_count > 0
        if not valid.any():
            return sim.sum() * 0.0
        mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_count[valid].float()
        return -mean_log_prob_pos.mean()


def build_loss(
    name: str,
    embedding_dim: int,
    num_classes: int,
    scale: float = 30.0,
    margin: float = 0.35,
    sub_centers: int = 3,
    label_smoothing: float = 0.0,
) -> nn.Module:
    key = name.lower()
    if key == "arcface":
        return ArcFaceLoss(embedding_dim, num_classes, scale=scale, margin=margin, label_smoothing=label_smoothing)
    if key == "cosface":
        return CosFaceLoss(embedding_dim, num_classes, scale=scale, margin=margin, label_smoothing=label_smoothing)
    if key == "subcenter_arcface":
        return SubCenterArcFaceLoss(
            embedding_dim,
            num_classes,
            sub_centers=sub_centers,
            scale=scale,
            margin=margin,
            label_smoothing=label_smoothing,
        )
    if key == "supcon":
        return SupConLoss(temperature=1.0 / max(1.0, scale))
    raise ValueError(f"Unknown loss '{name}'. Choose from arcface, cosface, subcenter_arcface, supcon.")
