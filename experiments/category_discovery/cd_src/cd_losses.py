from __future__ import annotations

import torch
from torch import nn
from typing import Dict, Tuple, Optional
from loguru import logger

from src.losses import CrossEntropyLoss, PairwiseCELoss
from src.losses import PairwiseCELossRegularized, PairwiseCELossRegularizedGW
from src.utils.enums import Space


class CategoryDiscoveryLoss(nn.Module):
    """
    Joint loss for Category Discovery:
      - Supervised Cross Entropy loss on labeled data
      - Contrastive loss (InfoNCE / NT-Xent style) on unlabeled data

    This module follows the same API convention used in the repo:
        forward(...) -> (loss, stats_dict)
    """

    def __init__(
        self,
        space: Space,
        curvature: float,
        thau: float,
        lambda_sup: float = 1.0,
        lambda_unsup: float = 1.0,
        regularization: Optional[str] = None,
    ):
        super().__init__()

        self.lambda_sup = lambda_sup
        self.lambda_unsup = lambda_unsup

        # Supervised CE loss (manifold-invariant)
        self.sup_loss = CrossEntropyLoss()

        # Unsupervised contrastive loss (geometry-aware)
        base_params = {"space": space, "curvature": curvature, "thau": thau}

        if regularization is None or regularization is False:
            logger.info(f"[CategoryDiscoveryLoss] Using PairwiseCELoss ({space.value})")
            self.unsup_loss = PairwiseCELoss(**base_params)

        elif regularization == "covariance":
            logger.info(f"[CategoryDiscoveryLoss] Using PairwiseCELossRegularized ({space.value})")
            self.unsup_loss = PairwiseCELossRegularized(**base_params, lambda_cov=0.05)

        elif regularization == "gw":
            logger.info(f"[CategoryDiscoveryLoss] Using PairwiseCELossRegularizedGW ({space.value})")
            self.unsup_loss = PairwiseCELossRegularizedGW(
                **base_params,
                lambda_cov=0.05,
                lambda_gw=0.1,
            )
        else:
            raise ValueError(
                f"Unsupported regularization type: '{regularization}'. "
                f"Supported: [None/False, 'covariance', 'gw']"
            )

    def forward(
        self,
        labeled_logits: torch.Tensor,
        labeled_targets: torch.Tensor,
        unlabeled_z1: torch.Tensor,
        unlabeled_z2: torch.Tensor,
        unlabeled_fx: Optional[torch.Tensor] = None,
        unlabeled_fy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            labeled_logits: [B_l, C] classifier logits for labeled batch
            labeled_targets: [B_l] ground-truth labels

            unlabeled_z1: [B_u, D] embedding view 1 (manifold-aware)
            unlabeled_z2: [B_u, D] embedding view 2 (manifold-aware)

            unlabeled_fx: optional Euclidean backbone features view 1 (needed for GW regularization)
            unlabeled_fy: optional Euclidean backbone features view 2 (needed for GW regularization)

        Returns:
            total_loss: scalar
            stats: dict of logging metrics
        """

        # Supervised Loss
        sup_loss, sup_stats = self.sup_loss(labeled_logits, labeled_targets)

        # Unsupervised Loss
        if isinstance(self.unsup_loss, PairwiseCELossRegularizedGW):
            if unlabeled_fx is None or unlabeled_fy is None:
                raise ValueError(
                    "PairwiseCELossRegularizedGW requires unlabeled_fx and unlabeled_fy "
                    "(Euclidean backbone features)."
                )

            unsup_loss, unsup_stats = self.unsup_loss(
                f_x=unlabeled_fx,
                f_y=unlabeled_fy,
                z_x=unlabeled_z1,
                z_y=unlabeled_z2,
            )
        else:
            unsup_loss, unsup_stats = self.unsup_loss(unlabeled_z1, unlabeled_z2)

        total_loss = self.lambda_sup * sup_loss + self.lambda_unsup * unsup_loss

        stats = {
            "loss/sup": sup_loss.item(),
            "loss/unsup": unsup_loss.item(),
            "loss/total": total_loss.item(),
            "loss/lambda_sup": self.lambda_sup,
            "loss/lambda_unsup": self.lambda_unsup,
        }

        # merge stats
        stats.update({f"sup/{k}": v for k, v in sup_stats.items()})
        stats.update({f"unsup/{k}": v for k, v in unsup_stats.items()})

        return total_loss, stats