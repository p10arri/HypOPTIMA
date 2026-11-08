from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from geoopt.manifolds import PoincareBall

from src.utils.enums import Space


def _poincare_dist_matrix(
    x: torch.Tensor, y: torch.Tensor, manifold: PoincareBall
) -> torch.Tensor:
    # x: [N, D] -> [N, 1, D] ; y: [M, D] -> [1, M, D]
    return manifold.dist(x.unsqueeze(1), y.unsqueeze(0))


def pairwise_similarity(
    feats: torch.Tensor,
    space: Space,
    manifold: Optional[PoincareBall],
    use_hyperbolic: bool,
) -> torch.Tensor:
    """
    Returns the NEGATIVE distance similarity matrix used by InfoNCE.
    Larger = more similar.
    use_hyperbolic == True  -> Poincaré branch  (loss_distance)
    use_hyperbolic == False -> Euclidean branch (loss_angle)
    """
    if use_hyperbolic and space == Space.HYPERBOLIC:
        assert manifold is not None, "Hyperbolic branch needs a manifold."
        return -_poincare_dist_matrix(feats, feats, manifold)
    # Euclidean / angular branch (also used as the c==0 reference path)
    return -torch.cdist(feats, feats)


class LabelSmoothingLoss(nn.Module):
    """
    CE against a target that blends the hard one-hot with a soft `similarity`
    distribution (the confusion factor). `smoothing` controls the soft weight.

    target_smooth = onehot * (1 - smoothing) + smoothing * similarity
    """

    def __init__(self, epsilon: float = 0.1, num_classes: int = 2):
        super().__init__()
        self.epsilon = epsilon
        self.num_classes = num_classes
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self,
        logits: torch.Tensor,        # [N, K]
        target: torch.Tensor,        # [N]  (hard positive index, usually 0)
        similarity: torch.Tensor,    # [N, K] soft confusion target
        smoothing: float = 0.5,
    ) -> torch.Tensor:
        onehot = F.one_hot(target, logits.size(1)).float()
        target_smooth = onehot * (1.0 - smoothing) + smoothing * similarity
        return self.ce(logits, target_smooth)


class HypSupConLoss(nn.Module):
    """
    Supervised contrastive loss (SupCon / SimCLR).  When hyper_c > 0 the
    similarity is the negative Poincaré distance; otherwise negative cdist.
    """

    def __init__(
        self,
        space: Space,
        manifold: Optional[PoincareBall],
        temperature: float = 0.07,
        base_temperature: float = 0.07,
        use_hyperbolic: bool = False,
    ):
        super().__init__()
        self.space = space
        self.manifold = manifold
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.use_hyperbolic = use_hyperbolic

    def forward(
        self,
        features: torch.Tensor,           # [B, n_views, D]
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = features.device
        if features.dim() < 3:
            raise ValueError("features must be [bsz, n_views, ...]")
        if features.dim() > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        bsz = features.shape[0]
        if labels is not None:
            labels = labels.contiguous().view(-1, 1)
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = torch.eye(bsz, dtype=torch.float32, device=device)

        n_views = features.shape[1]
        contrast = torch.cat(torch.unbind(features, dim=1), dim=0)   # [B*V, D]

        sim = pairwise_similarity(
            contrast, self.space, self.manifold, self.use_hyperbolic
        )
        anchor_dot_contrast = sim / self.temperature

        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        mask = mask.repeat(n_views, n_views)
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1,
            torch.arange(bsz * n_views, device=device).view(-1, 1), 0,
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        denom = mask.sum(1)
        denom = torch.where(denom == 0, torch.ones_like(denom), denom)
        mean_log_prob_pos = (mask * log_prob).sum(1) / denom

        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.view(n_views, bsz).mean()


def info_nce_logits(
    features: torch.Tensor,        # [2B, D]  (two views stacked)
    confusion_factor: torch.Tensor,  # [2B, 2B] soft per-pair weights
    n_views: int,
    temperature: float,
    space: Space,
    manifold: Optional[PoincareBall],
    use_hyperbolic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Builds InfoNCE logits + the smoothing similarity (`log_confs`) reordered to
    [positives | negatives].
    """
    device = features.device
    b_ = 0.5 * int(features.size(0))
    labels = torch.cat([torch.arange(int(b_)) for _ in range(n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(device)

    sim = pairwise_similarity(features, space, manifold, use_hyperbolic)

    # drop the diagonal
    mask = torch.eye(labels.shape[0], dtype=torch.bool, device=device)
    labels = labels[~mask].view(labels.shape[0], -1)
    sim = sim[~mask].view(sim.shape[0], -1)
    confusion_factor = confusion_factor[~mask].view(confusion_factor.shape[0], -1)

    positives = sim[labels.bool()].view(labels.shape[0], -1)
    pos_confs = confusion_factor[labels.bool()].view(confusion_factor.shape[0], -1)
    negatives = sim[~labels.bool()].view(sim.shape[0], -1)
    neg_confs = confusion_factor[~labels.bool()].view(confusion_factor.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    log_confs = torch.cat([pos_confs, neg_confs], dim=1)
    target = torch.zeros(logits.shape[0], dtype=torch.long, device=device)

    logits = logits / temperature
    return logits, target, log_confs


class HypSelExLoss(nn.Module):
    def __init__(
        self,
        space: Space,
        curvature: float,
        n_epochs: int,
        temperature: float = 1.0,
        sup_con_weight: float = 0.35,
        unsupervised_smoothing: float = 1.0,
        n_views: int = 2,
        hyper_start_epoch: int = 0,
        hyper_end_epoch: int = 200,
        hyper_max_weight: float = 1.0,
        contrast_unlabel_only: bool = False,
    ):
        super().__init__()
        self.space = space
        self.n_views = n_views
        self.temperature = temperature
        self.sup_con_weight = sup_con_weight
        self.unsupervised_smoothing = unsupervised_smoothing
        self.hyper_start_epoch = hyper_start_epoch
        self.hyper_end_epoch = hyper_end_epoch
        self.hyper_max_weight = hyper_max_weight
        self.contrast_unlabel_only = contrast_unlabel_only

        self.manifold = (
            PoincareBall(c=curvature) if space == Space.HYPERBOLIC else None
        )

        # distance branch uses the manifold; angle branch forces Euclidean
        self.sup_dist = HypSupConLoss(
            space, self.manifold, temperature=0.07, use_hyperbolic=True
        )
        self.sup_angle = HypSupConLoss(
            space, self.manifold, temperature=0.07, use_hyperbolic=False
        )
        self.smooth = LabelSmoothingLoss()

        logger.info(
            f"[HypSelExLoss] space={space.value} sup_con_weight={sup_con_weight} "
            f"hyper ramp [{hyper_start_epoch},{hyper_end_epoch}] "
            f"max={hyper_max_weight} contrast_unlabel_only={contrast_unlabel_only}"
        )

    def _lambda_distance(self, epoch: int) -> float:
        denom = max((self.hyper_end_epoch - 1) - (self.hyper_start_epoch - 1), 1)
        lam = (epoch - (self.hyper_start_epoch - 1)) / denom
        lam = max(0.0, min(1.0, lam))
        return lam * self.hyper_max_weight

    def _branch(
        self,
        features: torch.Tensor,       # [2B, D] projected (manifold) features
        con_feats: torch.Tensor,      # contrastive subset (all or unlabeled)
        confusion_factor: torch.Tensor,
        sup_feats: torch.Tensor,      # [B_lab, 2, D]
        sup_labels: torch.Tensor,
        semisup_feats: torch.Tensor,  # [B, 2, D]
        proto_labels_list: List[torch.Tensor],
        use_hyperbolic: bool,
    ) -> torch.Tensor:
        # unsupervised InfoNCE
        logits, target, sim = info_nce_logits(
            con_feats, confusion_factor, self.n_views, self.temperature,
            self.space, self.manifold, use_hyperbolic,
        )
        loss = (1.0 - self.sup_con_weight) * self.smooth(
            logits, target, sim, self.unsupervised_smoothing
        )

        # supervised contrastive on the labeled rows
        sup = self.sup_dist if use_hyperbolic else self.sup_angle
        sup_loss = sup(sup_feats, labels=sup_labels)

        # hierarchical semi-supervised terms over feature-dim slices
        dim = semisup_feats.shape[-1]
        for i, proto_lbl in enumerate(proto_labels_list):
            sl = max(int(dim / 2 ** (i + 1)), 1)
            sup_loss = sup_loss + sup(
                semisup_feats[:, :, :sl], labels=proto_lbl
            ) / 2 ** (i + 1)

        loss = loss + self.sup_con_weight * sup_loss / 2.0
        return loss

    def forward(
        self,
        proj_features: torch.Tensor,     # [2B, D] projected geometric features
        mask_lab: torch.Tensor,          # [B] bool, labeled rows of view-1
        class_labels: torch.Tensor,      # [B] labels (labeled rows valid)
        confusion_factor: torch.Tensor,  # [2B, 2B] from prototype bank
        proto_labels_list: List[torch.Tensor],  # per-level cluster labels [2B]
        epoch: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        f1, f2 = proj_features.chunk(2)

        # contrastive subset
        if self.contrast_unlabel_only:
            c1, c2 = f1[~mask_lab], f2[~mask_lab]
            con_feats = torch.cat([c1, c2], dim=0)
        else:
            con_feats = proj_features

        # normalize the confusion factor to a row-stochastic soft target
        cf = confusion_factor
        cf = (cf - cf.min()) / (cf.max() - cf.min() + 1e-7)
        cf = cf / (cf.sum(dim=1, keepdim=True) + 1e-7)

        # supervised + semisup view stacks
        sup_feats = torch.cat(
            [f1[mask_lab].unsqueeze(1), f2[mask_lab].unsqueeze(1)], dim=1
        )
        sup_labels = class_labels[mask_lab]
        semisup_feats = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)

        loss_angle = self._branch(
            proj_features, con_feats, cf, sup_feats, sup_labels,
            semisup_feats, proto_labels_list, use_hyperbolic=False,
        )
        loss_distance = self._branch(
            proj_features, con_feats, cf, sup_feats, sup_labels,
            semisup_feats, proto_labels_list, use_hyperbolic=True,
        )

        lam = self._lambda_distance(epoch)
        total = (1.0 - lam) * loss_angle + lam * loss_distance

        stats = {
            "loss/total": float(total.item()),
            "loss/angle": float(loss_angle.item()),
            "loss/distance": float(loss_distance.item()),
            "hypselex/lambda_distance": lam,
        }
        return total, stats