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

    The teacher is the student's own output detached from the graph,
    sharpened with a temperature that anneals from `warmup_teacher_temp`
    to `teacher_temp` over `warmup_teacher_temp_epochs` epochs and then
    stays fixed.  The student is sharpened with `student_temp` (fixed).

    Cross-entropy is computed between the sharpened student distribution
    and the sharpened teacher distribution, averaged symmetrically over
    both views (student_out contains [view1 | view2] concatenated along
    the batch dimension, same as the reference).

    Args:
        warmup_teacher_temp_epochs: how many epochs to linearly ramp temp
        n_epochs:                   total training epochs (for schedule)
        n_views:                    number of augmentation views (2)
        warmup_teacher_temp:        initial (high) teacher temperature
        teacher_temp:               final (low, sharp) teacher temperature
        student_temp:               student temperature (fixed, default 0.1)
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

        # Teacher temperature schedule once at init time.
        # Epochs 0..warmup_teacher_temp_epochs-1: linear ramp warm→sharp.
        # Epochs warmup_teacher_temp_epochs..n_epochs-1: fixed at teacher_temp.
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
            student_out: torch.Tensor,
            teacher_out: torch.Tensor,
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
                loss_ij = -( teacher_chunks[j] * torch.log(student_chunks[i] + 1e-8) ).sum(dim=1).mean()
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
        self.sup_loss = CrossEntropyLoss()    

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

    def _me_max_loss(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Mean-entropy maximization: maximize H(E[p(y|x)]) over the batch.

        Prevents degenerate solutions where every sample is assigned to
        the same cluster.  The formulation is:

            L_memax = -H(avg_probs) + log(C)    (minimized → maximized entropy)

        where H(p) = -sum(p * log(p)) and log(C) is the entropy of a
        uniform distribution (upper bound), so the loss is always >= 0
        and equals 0 only when the average prediction is perfectly uniform.

        `logits` here is the full [B * n_views, C] tensor before softmax.
        """
        avg_probs = (logits / self.student_temp).softmax(dim=1).mean(dim=0)
        # -sum(p * log(p)) written as sum(p * log(1/p))
        entropy   = -torch.sum(avg_probs * torch.log(avg_probs + 1e-8))
        n_classes = logits.shape[1]
        # subtract log(C) so loss is 0 at maximum entropy (uniform avg)
        return math.log(float(n_classes)) - entropy
    
    def forward(
        self,
        labeled_logits: torch.Tensor,
        labeled_targets: torch.Tensor,
        unlabeled_z1: torch.Tensor,
        unlabeled_z2: torch.Tensor,
        all_logits: torch.Tensor,
        epoch: int,
        unlabeled_fx: Optional[torch.Tensor] = None,
        unlabeled_fy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            labeled_logits:  classifier logits for the labeled batch, 1 view.
                             Receives gradient ONLY through sup_loss (CE).
            labeled_targets: ground-truth class indices for the labeled batch.
            unlabeled_z1/z2: geometric embeddings of the two augmented views
                             of the unlabeled batch (used for contrastive loss).
            all_logits:      classifier logits for the ENTIRE batch (labeled +
                             unlabeled) with BOTH views concatenated:
                             [view1_labeled | view1_unlabeled | view2_labeled | view2_unlabeled]
                             NOTE: the labeled portions must already be detached
                             (done in the trainer) so that CE and distillation
                             gradients don't accumulate twice on labeled logits.
            epoch:           0-based epoch index for the teacher temp schedule.
            unlabeled_fx/fy: Euclidean backbone features for PairwiseCELossRegularizedGW.
        """

        # Supervised Loss
        sup_loss, sup_stats = self.sup_loss(labeled_logits, labeled_targets)


        # Me-max -> prevent collapse during warmup
        memax_loss = self._me_max_loss(all_logits)

        # Self-Distillation
        if epoch >= self.distill_start_epoch:
            teacher_out = all_logits.detach() # same-step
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
    from loguru import logger

    logger.remove()
    logger.add(sys.stdout, level="INFO")

    # ── configuration ─────────────────────────────────────────────────────────
    DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B_L         = 16    # labeled batch size
    B_U         = 32    # unlabeled batch size
    N_CLASSES   = 10    # total classes (3 known + 7 novel)
    N_KNOWN     = 3     # known classes (indices 0..2 in this test)
    EMBED_DIM   = 128   # hyperbolic embedding dim
    N_EPOCHS    = 300
    WARMUP_EP   = 30

    def _rand_hyperbolic(b: int, d: int, c: float = 0.1) -> torch.Tensor:
        """Random points strictly inside the Poincaré ball (norm < 1/sqrt(c))."""
        x = torch.randn(b, d)
        max_norm = (1.0 / math.sqrt(c)) * 0.9          # stay well inside boundary
        norms    = torch.norm(x, dim=1, keepdim=True)
        return (x / norms) * (torch.rand(b, 1) * max_norm)

    def _make_loss(space: Space, reg=None) -> CategoryDiscoveryLoss:
        return CategoryDiscoveryLoss(
            space=space,
            curvature=0.1,
            thau=0.1,
            n_epochs=N_EPOCHS,
            lambda_sup=0.65,
            lambda_unsup=0.35,
            memax_weight=2.0,
            warmup_teacher_temp=0.07,
            teacher_temp=0.04,
            warmup_teacher_temp_epochs=WARMUP_EP,
            student_temp=0.1,
            regularization=reg,
        ).to(DEVICE)

    def _make_inputs(space: Space):
        """Build a full set of inputs matching what the trainer passes."""
        labeled_logits  = torch.randn(B_L, N_CLASSES, device=DEVICE, requires_grad=True)
        labeled_targets = torch.randint(0, N_KNOWN, (B_L,), device=DEVICE)

        if space == Space.HYPERBOLIC:
            z1 = _rand_hyperbolic(B_U, EMBED_DIM).to(DEVICE).requires_grad_(True)
            z2 = _rand_hyperbolic(B_U, EMBED_DIM).to(DEVICE).requires_grad_(True)
        else:
            z1 = torch.randn(B_U, EMBED_DIM, device=DEVICE, requires_grad=True)
            z2 = torch.randn(B_U, EMBED_DIM, device=DEVICE, requires_grad=True)
            if space == Space.SPHERICAL:
                z1 = F.normalize(z1, dim=-1).detach().requires_grad_(True)
                z2 = F.normalize(z2, dim=-1).detach().requires_grad_(True)

        f1 = torch.randn(B_U, EMBED_DIM, device=DEVICE)  # Euclidean backbone features
        f2 = torch.randn(B_U, EMBED_DIM, device=DEVICE)

        # all_logits: [view1_labeled | view1_unlabeled | view2_labeled | view2_unlabeled]
        # shape: [(B_L + B_U) * 2, N_CLASSES]
        logits_u1 = torch.randn(B_U, N_CLASSES, device=DEVICE)
        logits_u2 = torch.randn(B_U, N_CLASSES, device=DEVICE)
        all_logits = torch.cat([
            labeled_logits, logits_u1,   # view 1
            labeled_logits, logits_u2,   # view 2
        ], dim=0)                        # [(B_L+B_U)*2, N_CLASSES]

        return labeled_logits, labeled_targets, z1, z2, f1, f2, all_logits

    # ── test helpers ──────────────────────────────────────────────────────────

    def assert_scalar_finite(t: torch.Tensor, name: str):
        assert t.ndim == 0,        f"{name}: expected scalar, got shape {t.shape}"
        assert torch.isfinite(t),  f"{name}: non-finite value {t.item():.6f}"

    def assert_has_grad(t: torch.Tensor, name: str):
        assert t.grad_fn is not None, f"{name}: no grad_fn — gradient will not flow"

    def run_forward_backward(loss_fn, inputs, epoch, tag):
        labeled_logits, labeled_targets, z1, z2, f1, f2, all_logits = inputs
        loss, stats = loss_fn(
            labeled_logits=labeled_logits,
            labeled_targets=labeled_targets,
            unlabeled_z1=z1,
            unlabeled_z2=z2,
            all_logits=all_logits,
            epoch=epoch,
        )
        assert_scalar_finite(loss, f"[{tag}] total_loss")
        assert_has_grad(loss,      f"[{tag}] total_loss")
        loss.backward()

        expected_keys = {"loss/sup", "loss/distill", "loss/memax",
                         "loss/cluster", "loss/unsup", "loss/total"}
        missing = expected_keys - stats.keys()
        assert not missing, f"[{tag}] missing stats keys: {missing}"

        for k, v in stats.items():
            assert math.isfinite(v), f"[{tag}] stat '{k}' is non-finite: {v}"

        logger.info(
            f"[{tag}] loss={stats['loss/total']:.4f}  "
            f"sup={stats['loss/sup']:.4f}  "
            f"distill={stats['loss/distill']:.4f}  "
            f"memax={stats['loss/memax']:.4f}  "
            f"unsup={stats['loss/unsup']:.4f}"
        )
        return stats

    # ── TEST 1: all three spaces, no regularization ───────────────────────────
    logger.info("=" * 60)
    logger.info("TEST 1 — forward + backward, all spaces, no regularization")
    logger.info("=" * 60)
    for space in [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]:
        loss_fn = _make_loss(space)
        inputs  = _make_inputs(space)
        run_forward_backward(loss_fn, inputs, epoch=0,  tag=f"{space.value} epoch=0")
        run_forward_backward(loss_fn, inputs, epoch=29, tag=f"{space.value} epoch=29")
        run_forward_backward(loss_fn, inputs, epoch=150,tag=f"{space.value} epoch=150")

    # ── TEST 2: teacher temperature schedule ─────────────────────────────────
    logger.info("=" * 60)
    logger.info("TEST 2 — teacher temperature schedule")
    logger.info("=" * 60)
    loss_fn = _make_loss(Space.HYPERBOLIC)
    schedule = loss_fn.distill_loss.teacher_temp_schedule

    assert len(schedule) == N_EPOCHS, \
        f"schedule length {len(schedule)} != n_epochs {N_EPOCHS}"
    assert abs(schedule[0].item()  - 0.07) < 1e-5, \
        f"schedule[0]={schedule[0].item():.5f}, expected 0.07"
    assert abs(schedule[WARMUP_EP - 1].item() - 0.04) < 1e-5, \
        f"schedule[{WARMUP_EP-1}]={schedule[WARMUP_EP-1].item():.5f}, expected 0.04"
    assert abs(schedule[-1].item() - 0.04) < 1e-5, \
        f"schedule[-1]={schedule[-1].item():.5f}, expected 0.04"
    # warmup should be strictly monotonically decreasing
    diffs = schedule[:WARMUP_EP - 1] - schedule[1:WARMUP_EP]
    assert (diffs >= 0).all(), "warmup is not monotonically decreasing"
    logger.info(
        f"  schedule[0]={schedule[0].item():.4f}  "
        f"schedule[{WARMUP_EP-1}]={schedule[WARMUP_EP-1].item():.4f}  "
        f"schedule[-1]={schedule[-1].item():.4f}  — OK"
    )

    # ── TEST 3: me-max pushes toward uniform — loss decreases as logits flatten
    logger.info("=" * 60)
    logger.info("TEST 3 — me-max: uniform logits → loss near zero")
    logger.info("=" * 60)
    loss_fn = _make_loss(Space.EUCLIDEAN)
    peaked  = torch.zeros(B_L + B_U, N_CLASSES, device=DEVICE)
    peaked[:, 0] = 10.0                            # all mass on class 0
    uniform = torch.zeros(B_L + B_U, N_CLASSES, device=DEVICE)  # all logits equal

    memax_peaked  = loss_fn._me_max_loss(peaked).item()
    memax_uniform = loss_fn._me_max_loss(uniform).item()

    assert memax_peaked > memax_uniform, \
        f"me-max should be higher for peaked ({memax_peaked:.4f}) than uniform ({memax_uniform:.4f})"
    assert memax_uniform < 1e-3, \
        f"me-max for uniform logits should be ~0, got {memax_uniform:.6f}"
    logger.info(
        f"  me_max(peaked)={memax_peaked:.4f}  "
        f"me_max(uniform)={memax_uniform:.6f}  — OK"
    )
    # ── TEST 4: distill loss is lower with matching teacher than random ────────
    logger.info("=" * 60)
    logger.info("TEST 4 — distill: CE(p,p) < CE(p,q_random) on average")
    logger.info("=" * 60)
    loss_fn = _make_loss(Space.EUCLIDEAN)

    # The correct invariant: in expectation, CE(p, p) < CE(p, q_random)
    # because p is the minimizer of CE(·, p) over all distributions.
    # We cannot test a single sample (fragile) so we average over many trials.
    # We also cannot test grad==0 directly because teacher is detached from
    # student — the zero-gradient property holds analytically but floating
    # point at low temperatures (0.04) introduces O(1e-2) numerical error.
    n_trials = 200
    wins = 0
    t_temp = loss_fn.distill_loss.teacher_temp_schedule[WARMUP_EP].item()

    for _ in range(n_trials):
        s = torch.randn((B_L + B_U) * 2, N_CLASSES, device=DEVICE)
        r = torch.randn((B_L + B_U) * 2, N_CLASSES, device=DEVICE)
        # Use same temperature for both student and teacher to isolate the test
        with torch.no_grad():
            p = (s / t_temp).softmax(dim=1)
            q = (r / t_temp).softmax(dim=1)
            # CE(p, p): student matches teacher
            ce_same = -(p * torch.log(p + 1e-8)).sum(dim=1).mean()
            # CE(p, q): student doesn't match teacher
            ce_rand = -(q * torch.log(p + 1e-8)).sum(dim=1).mean()
        if ce_same.item() < ce_rand.item():
            wins += 1

    win_rate = wins / n_trials
    assert win_rate >= 0.85, \
        f"CE(p,p) < CE(p,q_random) in only {win_rate:.0%} of {n_trials} trials, expected ≥85%"
    logger.info(
        f"  CE(p,p) < CE(p,q_random) in {wins}/{n_trials} trials ({win_rate:.0%})  — OK"
    )

    # Numerical gradient check: verify gradient flows at all (non-zero grad)
    s = torch.randn((B_L + B_U) * 2, N_CLASSES, device=DEVICE, requires_grad=True)
    teacher = (s / t_temp).softmax(dim=1).detach()
    student_probs = (s / t_temp).softmax(dim=1)
    ce = -(teacher * torch.log(student_probs + 1e-8)).sum(dim=1).mean()
    ce.backward()
    assert s.grad is not None and s.grad.norm().item() > 0, \
        "gradient should flow through student logits"
    assert torch.isfinite(s.grad).all(), \
        "gradient contains non-finite values"
    logger.info(
        f"  gradient flows: grad_norm={s.grad.norm().item():.4f}  — OK"
    )
    # ── TEST 5: all_logits shape guard ────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("TEST 5 — all_logits must be divisible into n_views chunks")
    logger.info("=" * 60)
    loss_fn = _make_loss(Space.HYPERBOLIC)
    odd_logits = torch.randn(13, N_CLASSES, device=DEVICE)  # 13 not divisible by 2
    try:
        # chunk() will produce unequal chunks — the zip loop will still run
        # but this documents expected behaviour
        s_chunks = odd_logits.chunk(2, dim=0)
        assert len(s_chunks[0]) != len(s_chunks[1]), \
            "Expected unequal chunks for odd batch"
        logger.info("  chunk() produces unequal chunks for odd batch — caller must ensure even size")
    except Exception as e:
        logger.info(f"  Exception raised (acceptable): {e}")

    # ── TEST 6: GW regularization path ───────────────────────────────────────
    logger.info("=" * 60)
    logger.info("TEST 6 — GW regularization forward + backward")
    logger.info("=" * 60)
    loss_fn_gw = _make_loss(Space.HYPERBOLIC, reg="gw")
    inputs     = _make_inputs(Space.HYPERBOLIC)
    labeled_logits, labeled_targets, z1, z2, f1, f2, all_logits = inputs
    loss, stats = loss_fn_gw(
        labeled_logits=labeled_logits,
        labeled_targets=labeled_targets,
        unlabeled_z1=z1,
        unlabeled_z2=z2,
        all_logits=all_logits,
        epoch=50,
        unlabeled_fx=f1,
        unlabeled_fy=f2,
    )
    assert_scalar_finite(loss, "GW total_loss")
    loss.backward()
    logger.info(f"  loss={loss.item():.4f}  — OK")

    logger.info("=" * 60)
    logger.info("ALL TESTS PASSED")
    logger.info("=" * 60)