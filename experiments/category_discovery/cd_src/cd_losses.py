from __future__ import annotations

import math
import torch
from torch import nn
from typing import Dict, Tuple, Optional
from loguru import logger
from geoopt.manifolds import PoincareBall

from torch.nn import functional as F
from src.losses import CrossEntropyLoss, PairwiseCELoss
from src.losses import PairwiseCELossRegularized, PairwiseCELossRegularizedGW
from src.utils.enums import Space

class DistillLoss(nn.Module):
    """
    Self-distillation clustering loss adapted from HypSimGCD.
    """

    def __init__(
            self,
            warmup_teacher_temp_epochs: int,
            n_epochs: int,
            n_views: int = 2,
            warmup_teacher_temp: float = 0.07,
            teacher_temp: float = 0.04,
            student_temp: float = 0.1,
        ):
        super().__init__()
        self.student_temp = student_temp
        self.n_views = n_views

        warmup = torch.linspace(warmup_teacher_temp, teacher_temp, warmup_teacher_temp_epochs)

        fixed  = torch.full((n_epochs - warmup_teacher_temp_epochs,), teacher_temp)
        self.register_buffer("teacher_temp_schedule", torch.cat([warmup, fixed]))

        logger.info(
            f"[DistillLoss] teacher_temp: {warmup_teacher_temp} → {teacher_temp} "
            f"over {warmup_teacher_temp_epochs} warmup epochs "
            f"(total {n_epochs} epochs) | student_temp={student_temp}"
        )

    def forward(
            self,
            student_out: torch.Tensor, # [(B_l+B_u)*2, C]  live
            teacher_out: torch.Tensor, # [(B_l+B_u)*2, C]  detached
            epoch: int,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:

        epoch = min(epoch, len(self.teacher_temp_schedule) - 1)
        t_temp = self.teacher_temp_schedule[epoch].item()

        # Divide logits
        student_probs = (student_out / self.student_temp).softmax(dim=1)
        teacher_probs = (teacher_out / t_temp).softmax(dim=1).detach()

        # Split into per-view chunks: each is [B, C]
        student_chunks = student_probs.chunk(self.n_views, dim=0)
        teacher_chunks = teacher_probs.chunk(self.n_views, dim=0)

        # Symmetric cross-entropy
        total_loss = torch.tensor(0.0, device=student_out.device)
        n_pairs = 0
        for i in range(self.n_views):
            for j in range(self.n_views):
                if i == j:
                    continue
                # CE(student_i, teacher_j): student view i predicts teacher view j
                loss_ij = -(teacher_chunks[j] * torch.log(student_chunks[i] + 1e-8) ).sum(dim=1).mean()
                total_loss = total_loss + loss_ij
                n_pairs += 1

        total_loss = total_loss / n_pairs

        stats = {
            "loss/distill": total_loss.item(),
            "distill/teacher_temp": t_temp,
            "distill/student_temp": self.student_temp,
        }
        return total_loss, stats
    

class CategoryDiscoveryLoss(nn.Module):
    """
    Joint loss for Category Discovery:
      - Supervised Cross Entropy loss on labeled data
      - DistillLoss on all-data logits 
      - Contrastive loss (InfoNCE / NT-Xent style) on unlabeled data

    me-max regularization applied on top of the distillation term to prevent cluster collapse (all samples → one cluster).
    """

    def __init__(
        self,
        space: Space,
        curvature: float,
        thau: float,
        n_epochs: int,
        lambda_sup: float = 0.65,
        lambda_unsup: float = 0.35,
        memax_weight: float = 2.0,
        warmup_teacher_temp: float = 0.07,
        teacher_temp: float = 0.04,
        warmup_teacher_temp_epochs: int = 30,
        student_temp: float = 0.1,
        regularization: Optional[str] = None,
    ):
        super().__init__()

        self.lambda_sup   = lambda_sup
        self.lambda_unsup = lambda_unsup
        self.memax_weight = memax_weight
        self.student_temp = student_temp

        # Epoch from whcih distillation becomes active
        self.distill_start_epoch = warmup_teacher_temp_epochs
        
        # Supervised loss
        self.sup_loss_fn = CrossEntropyLoss()    

        # Self-distillation
        self.distill_loss = DistillLoss(
            warmup_teacher_temp_epochs=warmup_teacher_temp_epochs,
            n_epochs=n_epochs,
            n_views=2,
            warmup_teacher_temp=warmup_teacher_temp,
            teacher_temp=teacher_temp,
            student_temp=student_temp,
        )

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
                lambda_gw=0.1,
            )
        else:
            raise ValueError(
                f"Unsupported regularization type: '{regularization}'. "
                f"Supported: [None/False, 'covariance', 'gw']"
            )

        logger.info(
            f"[CategoryDiscoveryLoss] distillation deferred until epoch "
            f"{self.distill_start_epoch} | "
            f"lambda_sup={lambda_sup} lambda_unsup={lambda_unsup} "
            f"memax_weight={memax_weight}"
        )

    def _sup_loss(
        self,
        labeled_logits: torch.Tensor,   # [B_l, C]  live — from out_l["logits"]
        labeled_targets: torch.Tensor,  # [B_l]
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Temperature scaling (/student_temp) on CrossEntropyLoss.
        """
        scaled = labeled_logits / self.student_temp     # [B_l, C]
        loss, sup_stats = self.sup_loss_fn(scaled, labeled_targets)
        return loss, sup_stats
 

    def _me_max_loss(self, student_out: torch.Tensor) -> torch.Tensor:
        "Extracted from HypSimGCD: https://github.com/Visual-AI/HypCD/blob/main/train/train_HypSimGCD.py#L295"
        avg_probs = (student_out / self.student_temp).softmax(dim=1).mean(dim=0)
        loss = -torch.sum(torch.log(avg_probs ** (-avg_probs))) + math.log(float(len(avg_probs)))
        return loss
    
    def forward(
        self,
        labeled_logits: torch.Tensor,    # [B_l, C]  LIVE — no detach
        labeled_targets: torch.Tensor,   # [B_l]
        unlabeled_z1: torch.Tensor,      # [B_u, D]  geometric embeddings view 1
        unlabeled_z2: torch.Tensor,      # [B_u, D]  geometric embeddings view 2
        all_logits: torch.Tensor,        # [(B_l+B_u)*2, C]  LIVE — no detach on labeled
        epoch: int,
        unlabeled_fx: Optional[torch.Tensor] = None,   # [B_u, D_feat] Euclidean feats
        unlabeled_fy: Optional[torch.Tensor] = None,   # [B_u, D_feat]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        # Supervised Loss
        sup_loss, sup_stats = self._sup_loss(labeled_logits, labeled_targets)


        # Me-max -> prevent collapse during warmup
        memax_loss = self._me_max_loss(all_logits)

        # Self-Distillation
        if epoch >= self.distill_start_epoch:
            teacher_out = all_logits.detach() # same-step teacher
            distill_loss, distill_stats = self.distill_loss(
                all_logits, teacher_out, epoch
            )
        else:
            distill_loss = torch.tensor(0.0, device=all_logits.device)
            distill_stats = {
                "loss/distill":         0.0,
                "distill/teacher_temp": self.distill_loss.teacher_temp_schedule[
                    min(epoch, len(self.distill_loss.teacher_temp_schedule) - 1)
                ].item(),
                "distill/student_temp": self.distill_loss.student_temp,
            }

        
        cluster_loss = distill_loss + self.memax_weight * memax_loss

        # Unsupervised Contrastive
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

        # Total loss: loss  = (1 - lambda_sup) * cluster_loss + lambda_sup * (cls_loss + contrastive_loss)
        total_loss = (
              self.lambda_sup   * sup_loss
            + self.lambda_unsup * (cluster_loss + unsup_loss)
            )

        stats = {
            "loss/sup":      sup_loss.item(),
            "loss/distill":  distill_loss.item(),
            "loss/memax":    memax_loss.item(),
            "loss/cluster":  cluster_loss.item(),
            "loss/unsup":    unsup_loss.item(),
            "loss/total":    total_loss.item(),
        }
        stats.update({f"sup/{k}":     v for k, v in sup_stats.items()})
        stats.update({f"distill/{k}": v for k, v in distill_stats.items()})
        stats.update({f"unsup/{k}":   v for k, v in unsup_stats.items()})

        return total_loss, stats


if __name__ == "__main__":
    import sys
    logger.remove()
    logger.add(sys.stdout, level="INFO")
 
    DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B_L, B_U  = 16, 32
    N_CLASSES = 10
    N_KNOWN   = 3
    EMBED_DIM = 128
    N_EPOCHS  = 300
    WARMUP_EP = 30
 
    def _rand_hyp(b, d, c=0.1):
        x     = torch.randn(b, d)
        norms = torch.norm(x, dim=1, keepdim=True)
        return (x / norms) * (torch.rand(b, 1) * (1.0 / math.sqrt(c)) * 0.9)
 
    def _make_loss(space, reg=None):
        return CategoryDiscoveryLoss(
            space=space, curvature=0.1, thau=0.1,
            n_epochs=N_EPOCHS, lambda_sup=0.65, lambda_unsup=0.35,
            memax_weight=2.0, warmup_teacher_temp=0.07, teacher_temp=0.04,
            warmup_teacher_temp_epochs=WARMUP_EP, student_temp=0.1,
            regularization=reg,
        ).to(DEVICE)
 
    def _make_inputs(space):
        # FIX: labeled_logits LIVE (no detach) — trainer does NOT detach them
        labeled_logits  = torch.randn(B_L, N_CLASSES, device=DEVICE, requires_grad=True)
        labeled_targets = torch.randint(0, N_KNOWN, (B_L,), device=DEVICE)
 
        if space == Space.HYPERBOLIC:
            z1 = _rand_hyp(B_U, EMBED_DIM).to(DEVICE).requires_grad_(True)
            z2 = _rand_hyp(B_U, EMBED_DIM).to(DEVICE).requires_grad_(True)
        else:
            z1 = torch.randn(B_U, EMBED_DIM, device=DEVICE, requires_grad=True)
            z2 = torch.randn(B_U, EMBED_DIM, device=DEVICE, requires_grad=True)
            if space == Space.SPHERICAL:
                z1 = F.normalize(z1, dim=-1).detach().requires_grad_(True)
                z2 = F.normalize(z2, dim=-1).detach().requires_grad_(True)
 
        f1 = torch.randn(B_U, EMBED_DIM, device=DEVICE)
        f2 = torch.randn(B_U, EMBED_DIM, device=DEVICE)
 
        logits_u1 = torch.randn(B_U, N_CLASSES, device=DEVICE)
        logits_u2 = torch.randn(B_U, N_CLASSES, device=DEVICE)
 
        # FIX: labeled rows present in BOTH halves, NO detach
        all_logits = torch.cat([
            labeled_logits, logits_u1,   # view-1 half
            labeled_logits, logits_u2,   # view-2 half
        ], dim=0)   # [(B_L+B_U)*2, N_CLASSES]
 
        return labeled_logits, labeled_targets, z1, z2, f1, f2, all_logits
 
    def run_fwd_bwd(loss_fn, inputs, epoch, tag):
        labeled_logits, labeled_targets, z1, z2, f1, f2, all_logits = inputs
        loss, stats = loss_fn(
            labeled_logits=labeled_logits, labeled_targets=labeled_targets,
            unlabeled_z1=z1, unlabeled_z2=z2,
            all_logits=all_logits, epoch=epoch,
        )
        assert loss.ndim == 0 and torch.isfinite(loss), f"[{tag}] non-finite loss {loss}"
        assert loss.grad_fn is not None,                 f"[{tag}] no grad_fn"
        loss.backward()
        for k, v in stats.items():
            assert math.isfinite(v), f"[{tag}] stat {k} non-finite: {v}"
        logger.info(
            f"[{tag}] total={stats['loss/total']:.4f} "
            f"sup={stats['loss/sup']:.4f} "
            f"distill={stats['loss/distill']:.4f} "
            f"memax={stats['loss/memax']:.4f} "
            f"unsup={stats['loss/unsup']:.4f}"
        )
 
    # TEST 1 — forward+backward, all spaces
    logger.info("=" * 60)
    logger.info("TEST 1 — forward + backward, all spaces")
    logger.info("=" * 60)
    for space in [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]:
        lf  = _make_loss(space)
        inp = _make_inputs(space)
        run_fwd_bwd(lf, inp, 0,   f"{space.value} e=0")
        run_fwd_bwd(lf, inp, 29,  f"{space.value} e=29")
        run_fwd_bwd(lf, inp, 150, f"{space.value} e=150")
 
    # TEST 2 — sup_loss: temperature scaling + no double-scaling
    logger.info("=" * 60)
    logger.info("TEST 2 — sup_loss: /student_temp before CE, matches F.cross_entropy")
    logger.info("=" * 60)
    lf      = _make_loss(Space.EUCLIDEAN)
    logits  = torch.randn(B_L, N_CLASSES, device=DEVICE)
    targets = torch.randint(0, N_KNOWN, (B_L,), device=DEVICE)
 
    our_loss, _ = lf._sup_loss(logits, targets)
    ref_loss    = F.cross_entropy(logits / 0.1, targets)   # reference scaling
    assert abs(our_loss.item() - ref_loss.item()) < 1e-5, \
        f"sup_loss mismatch: ours={our_loss.item():.6f} ref={ref_loss.item():.6f}"
    logger.info(f"  ours={our_loss.item():.6f}  ref={ref_loss.item():.6f}  — OK")
 
    # TEST 3 — me-max matches reference formula exactly
    logger.info("=" * 60)
    logger.info("TEST 3 — me-max formula matches HypSimGCD reference")
    logger.info("=" * 60)
    lf       = _make_loss(Space.EUCLIDEAN)
    logits_t = torch.randn((B_L + B_U) * 2, N_CLASSES, device=DEVICE)
 
    our_mm  = lf._me_max_loss(logits_t).item()
    avg_p   = (logits_t / 0.1).softmax(dim=1).mean(dim=0)
    ref_mm  = (-torch.sum(torch.log(avg_p ** (-avg_p))) + math.log(float(N_CLASSES))).item()
    assert abs(our_mm - ref_mm) < 1e-5, f"me-max mismatch: {our_mm:.6f} vs {ref_mm:.6f}"
 
    uniform = torch.zeros((B_L + B_U) * 2, N_CLASSES, device=DEVICE)
    peaked  = torch.zeros_like(uniform); peaked[:, 0] = 10.0
    assert lf._me_max_loss(uniform).item() < 1e-5
    assert lf._me_max_loss(peaked).item() > lf._me_max_loss(uniform).item()
    logger.info(f"  ours={our_mm:.6f}  ref={ref_mm:.6f}  peaked > uniform — OK")
 
    # TEST 4 — teacher schedule
    logger.info("=" * 60)
    logger.info("TEST 4 — teacher temperature schedule")
    logger.info("=" * 60)
    lf = _make_loss(Space.HYPERBOLIC)
    s  = lf.distill_loss.teacher_temp_schedule
    assert len(s) == N_EPOCHS
    assert abs(s[0].item()          - 0.07) < 1e-5
    assert abs(s[WARMUP_EP - 1].item() - 0.04) < 1e-5
    assert abs(s[-1].item()         - 0.04) < 1e-5
    assert (s[:WARMUP_EP - 1] - s[1:WARMUP_EP] >= 0).all(), "warmup not monotone"
    logger.info("  schedule correct — OK")
 
    # TEST 5 — GW regularization path
    logger.info("=" * 60)
    logger.info("TEST 5 — GW regularization forward + backward")
    logger.info("=" * 60)
    lf_gw = _make_loss(Space.HYPERBOLIC, reg="gw")
    inp   = _make_inputs(Space.HYPERBOLIC)
    labeled_logits, labeled_targets, z1, z2, f1, f2, all_logits = inp
    loss, stats = lf_gw(
        labeled_logits=labeled_logits, labeled_targets=labeled_targets,
        unlabeled_z1=z1, unlabeled_z2=z2,
        all_logits=all_logits, epoch=50,
        unlabeled_fx=f1, unlabeled_fy=f2,
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    logger.info(f"  loss={loss.item():.4f} — OK")
 
    # TEST 6 — gradient flows through labeled logits into all three losses
    logger.info("=" * 60)
    logger.info("TEST 6 — labeled logits receive gradient from sup + distill + memax")
    logger.info("=" * 60)
    lf     = _make_loss(Space.EUCLIDEAN)
    inp    = _make_inputs(Space.EUCLIDEAN)
    labeled_logits, labeled_targets, z1, z2, f1, f2, all_logits = inp
 
    loss, _ = lf(
        labeled_logits=labeled_logits, labeled_targets=labeled_targets,
        unlabeled_z1=z1, unlabeled_z2=z2,
        all_logits=all_logits, epoch=150,   # past distill_start so all 3 terms active
    )
    loss.backward()
    assert labeled_logits.grad is not None, "no grad on labeled_logits"
    assert torch.isfinite(labeled_logits.grad).all(), "non-finite grad on labeled_logits"
    assert labeled_logits.grad.norm().item() > 0, "zero grad on labeled_logits"
    logger.info(f"  labeled_logits grad_norm={labeled_logits.grad.norm().item():.4f} — OK")
 
    logger.info("=" * 60)
    logger.info("ALL TESTS PASSED")
    logger.info("=" * 60)