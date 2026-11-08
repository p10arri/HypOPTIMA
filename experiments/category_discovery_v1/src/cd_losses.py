from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from loguru import logger
from geoopt.manifolds import PoincareBall

from src.utils.enums import Space


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al.), geometry-aware.
    Reference: HobbitLong/SupContrast, adapted for hyperbolic distance in HypGCD.

    features: [B, n_views, D]
    When hyper=True, similarity = -hyperbolic_distance; otherwise cosine similarity.
    Degenerates to SimCLR (unsupervised) if both labels and mask are None.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        contrast_mode: str = "all",
        base_temperature: float = 0.07,
        hyper: bool = False,
        curvature: float = 0.1,
    ):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature
        self.hyper = hyper
        self.curvature = curvature
        self.manifold = PoincareBall(c=curvature) if hyper else None

    def _similarity(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.hyper:
            # negative pairwise hyperbolic distance as similarity proxy
            return -self.manifold.dist(a.unsqueeze(1), b.unsqueeze(0))
        return torch.matmul(
            F.normalize(a, dim=-1, p=2),
            F.normalize(b, dim=-1, p=2).T,
        )

    def forward(
        self,
        features: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = features.device

        if features.dim() < 3:
            raise ValueError(
                "`features` needs to be [bsz, n_views, ...], at least 3 dims required"
            )
        if features.dim() > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError("Cannot define both `labels` and `mask`")
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32, device=device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError("Num of labels does not match num of features")
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == "one":
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == "all":
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError(f"Unknown mode: {self.contrast_mode}")

        # similarity logits
        anchor_dot_contrast = self._similarity(anchor_feature, contrast_feature) / self.temperature

        # numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count, device=device).view(-1, 1),
            0,
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, torch.ones_like(mask_pos_pairs), mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        loss = -mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()
        return loss


def info_nce_logits(
    features: torch.Tensor,
    n_views: int,
    temperature: float,
    hyper: bool,
    curvature: float,
    manifold: Optional[PoincareBall],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    SimCLR-style InfoNCE logits. features: [n_views * B, D].
    hyper=True uses negative hyperbolic distance; otherwise cosine similarity.
    """
    device = features.device
    b_ = int(0.5 * features.size(0))

    labels = torch.cat([torch.arange(b_) for _ in range(n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(device)

    if hyper:
        similarity_matrix = -manifold.dist(features.unsqueeze(1), features.unsqueeze(0))
    else:
        f = F.normalize(features, dim=-1, p=2)
        similarity_matrix = torch.matmul(f, f.T)

    # discard the main diagonal
    diag_mask = torch.eye(labels.shape[0], dtype=torch.bool, device=device)
    labels = labels[~diag_mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~diag_mask].view(similarity_matrix.shape[0], -1)

    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    out_labels = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
    logits = logits / temperature
    return logits, out_labels


class CategoryDiscoveryLoss(nn.Module):
    """
    HypGCD-style contrastive Category Discovery loss (no logits/distillation/me-max).

    Per geometry g in {angle (cosine), distance (hyperbolic)}:
        loss_g = (1 - sup_con_weight) * InfoNCE_g(con_feats)
               +      sup_con_weight  * SupCon_g(labeled views, labeled targets)

    Geometries blended by an epoch-scheduled lambda_distance ramping
    0 -> hyper_max_weight between hyper_start_epoch and hyper_end_epoch:

        total = (1 - lambda_distance) * loss_angle + lambda_distance * loss_distance
    """

    def __init__(
        self,
        space: Space,
        curvature: float,
        n_epochs: int,
        temperature: float = 1.0,
        sup_temperature: float = 0.07,
        distance_temperature: Optional[float] = None,
        distance_sup_temperature: Optional[float] = None,
        sup_con_weight: float = 0.5,
        n_views: int = 2,
        hyper_start_epoch: int = 0,
        hyper_end_epoch: int = 200,
        hyper_max_weight: float = 1.0,
        contrast_unlabel_only: bool = False,
        **kwargs,  # absorb unused legacy kwargs (thau, lambda_sup, memax_weight, ...)
    ):
        super().__init__()
        self.space = space
        self.curvature = curvature
        self.n_views = n_views
        self.temperature = temperature
        self.sup_temperature = sup_temperature
        self.sup_con_weight = sup_con_weight
        self.hyper_start_epoch = hyper_start_epoch
        self.hyper_end_epoch = hyper_end_epoch
        self.hyper_max_weight = hyper_max_weight
        self.contrast_unlabel_only = contrast_unlabel_only

        # Distance branch: falls back to the angle-branch values if not set,
        self.distance_temperature = distance_temperature if distance_temperature is not None else temperature
        self.distance_sup_temperature = distance_sup_temperature if distance_sup_temperature is not None else sup_temperature

        # The reference always uses both geometries (hyperbolic distance + angle).
        # Manifold is needed for the distance branch regardless of `space`.
        self.manifold = PoincareBall(c=curvature)

        self.sup_con_distance = SupConLoss(
            temperature=self.distance_sup_temperature, hyper=True, curvature=curvature
        )
        self.sup_con_angle = SupConLoss(
            temperature=self.sup_temperature, hyper=False, curvature=curvature
        )
        self.ce = nn.CrossEntropyLoss()

        if abs(self.curvature) < 1e-9:
            logger.warning(
                "[CategoryDiscoveryLoss] curvature≈0 — hyperbolic distance branch "
                "may be ill-conditioned. Set space.curvature > 0."
            )

        logger.info(
            f"[CategoryDiscoveryLoss] HypGCD contrastive | c={curvature} "
            f"sup_con_weight={sup_con_weight} "
            f"lambda_distance ramp {hyper_start_epoch}->{hyper_end_epoch} "
            f"max={hyper_max_weight} contrast_unlabel_only={contrast_unlabel_only} | "
            f"temperature(angle)={self.temperature} sup_temperature(angle)={self.sup_temperature} | "
            f"temperature(distance)={self.distance_temperature} sup_temperature(distance)={self.distance_sup_temperature}"
        )

    def _lambda_distance(self, epoch: int) -> float:
        denom = (self.hyper_end_epoch - 1) - (self.hyper_start_epoch - 1)
        ld = (epoch - (self.hyper_start_epoch - 1)) / max(denom, 1e-8)
        ld = max(0.0, min(1.0, ld))
        return ld * self.hyper_max_weight

    def _branch_loss(
        self,
        con_feats: torch.Tensor,      # [n_views * B_total, D]  contrastive features
        sup_feats: torch.Tensor,      # [B_lab, n_views, D]     labeled, view-stacked
        sup_labels: torch.Tensor,     # [B_lab]
        hyper: bool,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:


        # Unsupervised InfoNCE
        logits, targets = info_nce_logits(
            features=con_feats,
            n_views=self.n_views,
            temperature=self.distance_temperature if hyper else self.temperature,
            hyper=hyper,
            curvature=self.curvature,
            manifold=self.manifold,
        )
        unsup = self.ce(logits, targets)

        # Supervised contrastive
        sup_fn = self.sup_con_distance if hyper else self.sup_con_angle
        sup = sup_fn(sup_feats, labels=sup_labels)

        loss = (1.0 - self.sup_con_weight) * unsup + self.sup_con_weight * sup
        tag = "distance" if hyper else "angle"
        stats = {
            f"loss/unsup_{tag}": unsup.item(),
            f"loss/sup_{tag}": sup.item(),
        }

        return loss, stats

    def forward(
        self,
        z1: torch.Tensor,                 # [B_total, D]  geometric embeddings, view 1
        z2: torch.Tensor,                 # [B_total, D]  geometric embeddings, view 2
        labeled_targets: torch.Tensor,    # [B_lab]       targets for labeled rows
        mask_lab: torch.Tensor,           # [B_total]     bool: True where row is labeled
        epoch: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        z1, z2 are the two views' projector embeddings for the *same* set of
        samples (labeled + unlabeled interleaved). mask_lab marks labeled rows
        within a single view (length B_total).
        """
        mask_lab = mask_lab.bool()

        # Guard against identical labeled views
        if mask_lab.any() and not getattr(self, "_view_check_done", False):
            with torch.no_grad():
                view_diff = (z1[mask_lab] - z2[mask_lab]).abs().mean()
            if view_diff < 1e-6:
                logger.warning(
                    f"[CategoryDiscoveryLoss] labeled view1/view2 embeddings are "
                    f"(near-)identical (mean abs diff={view_diff.item():.2e}). "
                    f"SupCon on labeled data is only seeing trivial positive "
                    f"pairs — check that the labeled dataloader produces two "
                    f"independently augmented views."
                )
            self._view_check_done = True

        # Stack views like the reference: features = cat([view1, view2]) -> [2B, D]
        features = torch.cat([z1, z2], dim=0)

        # Contrastive (unsupervised) features
        if self.contrast_unlabel_only:
            f1 = z1[~mask_lab]
            f2 = z2[~mask_lab]
            con_feats = torch.cat([f1, f2], dim=0)
        else:
            con_feats = features

        # Supervised contrastive features: labeled rows, stacked as [B_lab, 2, D]
        f1_lab = z1[mask_lab]
        f2_lab = z2[mask_lab]
        sup_feats = torch.cat([f1_lab.unsqueeze(1), f2_lab.unsqueeze(1)], dim=1)
        sup_labels = labeled_targets

        # Two geometries
        loss_distance, stats_d = self._branch_loss(con_feats, sup_feats, sup_labels, hyper=True)
        loss_angle, stats_a = self._branch_loss(con_feats, sup_feats, sup_labels, hyper=False)

        # Epoch-scheduled blend
        ld = self._lambda_distance(epoch)
        total_loss = (1.0 - ld) * loss_angle + ld * loss_distance

        stats = {
            "loss/total": total_loss.item(),
            "loss/angle": loss_angle.item(),
            "loss/distance": loss_distance.item(),
            "lambda_distance": ld,
        }
        stats.update(stats_a)
        stats.update(stats_d)
        return total_loss, stats