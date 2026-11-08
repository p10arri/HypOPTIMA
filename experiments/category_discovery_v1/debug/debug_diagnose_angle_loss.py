"""
Diagnostic unit test: WHY IS `loss/angle` NOT DECREASING?

Two hypotheses are tested on minibatches, PLUS a third check that explains
the most common false alarm we hit in practice:

  H1 - NUMERICAL OVERFLOW: NaN/Inf in embeddings, the similarity matrix,
       exp(logits), or the loss/gradients themselves.

  H2 - REPRESENTATION COLLAPSE: The backbone/projector outputs embeddings
       that are (near-)identical for every sample in the batch.

  H3 - SCHEDULED-DOWN WEIGHT (not a bug): `CategoryDiscoveryLoss.forward()`
       never optimizes `loss_angle` in isolation -- it blends it with the
       hyperbolic-distance branch via an epoch-scheduled lambda:

           total_loss = (1 - ld) * loss_angle + ld * loss_distance
           ld = lambda_distance(epoch)   # ramps 0 -> hyper_max_weight
                                          # over [hyper_start_epoch, hyper_end_epoch]

       This script always backprops `loss_angle` IN ISOLATION (weight=1) to
       test H1/H2 -- which can look perfectly healthy (finite, diverse,
       strong gradient) even when, at the checkpoint's actual saved epoch,
       `(1 - ld)` has decayed close to zero and the REAL training loop was
       barely paying attention to the angle branch anymore. We now also
       reconstruct `ld` from the checkpoint's saved epoch + the loss config,
       and report the WEIGHTED gradient `(1 - ld) * grad_norm` alongside the
       isolated one, so "angle is broken" (H1/H2) can be told apart from
       "angle's weight was scheduled away" (H3).

  H4 - DISTANCE-BRANCH INSTABILITY (hyperbolic checkpoints only): for most
       checkpoints in practice, `ld` ends up near 1.0 by the time "best" is
       saved -- meaning the DISTANCE branch, not angle, is doing (almost)
       all the work. We've never actually checked whether *it's* healthy.
       This adds the same H1/H2-style probe (finite? collapsed?) to the
       distance branch, PLUS an embedding-norm-vs-Poincare-boundary check
       (mirrors the `boundary (1/sqrt(c))` logging in
       run_category_discovery_evaluation.py): hyperbolic distance grows
       unboundedly as points approach the ball edge, so embeddings sitting
       close to the boundary is a distinct, real failure mode that a
       finite/non-collapsed loss value alone won't catch.

  Also reports epoch_fraction = checkpoint_epoch / cfg.trainer.epochs, so
  you can tell "this checkpoint is late in a SHORT run" apart from "this
  checkpoint is early in a LONG run" -- both can show the same `ld`, but
  they imply very different remaining training dynamics.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from geoopt.manifolds import PoincareBall

from src.data.augmentations import NormalAugmentations, OCTHeavyAugmentations, TestTransform
from src.data.dataset_builder import NineClassesDatasetLoader
from src.utils.enums import Space, UnifiedLabelMap

from experiments.category_discovery_v1.src.kermany_dataset_builder import KermanyDatasetLoader
from experiments.category_discovery_v1.src.joint_loader import OCTCategoryDiscoveryLoader
from experiments.category_discovery_v1.src.cd_trainer import seed_all
from experiments.category_discovery_v1.src.cd_model_builder import build_model_cd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

EXPERIMENTS_TO_EVAL = {
    "EucViT_CD_finetuned": "results/EucViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
    "SphViT_CD_finetuned": "results/SphViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
    "HypViT_CD_finetuned": "results/HypViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
    "HypViT_Kermany_finetuned": "results/HypViT_Kermany/pretrain/category_discovery_finetune/models/best_model.pt",
}

N_BATCHES = 2

# Fallback loss hyperparameters -- must match CategoryDiscoveryLoss.__init__
# defaults exactly, used only when a value is absent from the experiment's
# own resolved cfg.loss.*
_LOSS_DEFAULTS = {
    "temperature": 1.0,
    "sup_temperature": 0.07,
    "distance_temperature": None,
    "distance_sup_temperature": None,
    "sup_con_weight": 0.5,
    "n_views": 2,
    "hyper_start_epoch": 0,
    "hyper_end_epoch": 200,
    "hyper_max_weight": 1.0,
}


# --------------------------------------------------------------------------
# Self-contained copy of the ANGLE loss  (hyper=False)
# --------------------------------------------------------------------------
class SupConLossAngle(nn.Module):
    """Cosine-similarity SupCon loss (hyper=False branch, verbatim logic)."""

    def __init__(self, temperature: float = 0.07, contrast_mode: str = "all",
                 base_temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        batch_size = features.shape[0]

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_feature = contrast_feature
        anchor_count = contrast_count

        a = F.normalize(anchor_feature, dim=-1, p=2)
        b = F.normalize(contrast_feature, dim=-1, p=2)
        anchor_dot_contrast = torch.matmul(a, b.T) / self.temperature

        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1,
            torch.arange(batch_size * anchor_count, device=device).view(-1, 1), 0,
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, torch.ones_like(mask_pos_pairs), mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        loss = -mean_log_prob_pos
        return loss.view(anchor_count, batch_size).mean()


def info_nce_logits_angle(features: torch.Tensor, n_views: int, temperature: float):
    """Cosine-similarity InfoNCE (hyper=False branch, verbatim logic)."""
    device = features.device
    b_ = int(0.5 * features.size(0))

    labels = torch.cat([torch.arange(b_) for _ in range(n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(device)

    f = F.normalize(features, dim=-1, p=2)
    similarity_matrix = torch.matmul(f, f.T)

    diag_mask = torch.eye(labels.shape[0], dtype=torch.bool, device=device)
    labels = labels[~diag_mask].view(labels.shape[0], -1)
    similarity_matrix_nodiag = similarity_matrix[~diag_mask].view(similarity_matrix.shape[0], -1)

    positives = similarity_matrix_nodiag[labels.bool()].view(labels.shape[0], -1)
    negatives = similarity_matrix_nodiag[~labels.bool()].view(similarity_matrix_nodiag.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    out_labels = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
    logits = logits / temperature
    return logits, out_labels, similarity_matrix


# --------------------------------------------------------------------------
# Self-contained copy of the DISTANCE loss (hyper=True) -- mirrors the angle
# functions above exactly, swapping cosine similarity for
# -PoincareBall.dist(). Only meaningful for Space.HYPERBOLIC checkpoints.
# --------------------------------------------------------------------------
class SupConLossDistance(nn.Module):
    """Hyperbolic-distance SupCon loss (hyper=True branch, verbatim logic)."""

    def __init__(self, manifold: PoincareBall, temperature: float = 0.07):
        super().__init__()
        self.manifold = manifold
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        batch_size = features.shape[0]

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_feature = contrast_feature
        anchor_count = contrast_count

        anchor_dot_contrast = -self.manifold.dist(
            anchor_feature.unsqueeze(1), contrast_feature.unsqueeze(0)
        ) / self.temperature

        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1,
            torch.arange(batch_size * anchor_count, device=device).view(-1, 1), 0,
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, torch.ones_like(mask_pos_pairs), mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        loss = -mean_log_prob_pos
        return loss.view(anchor_count, batch_size).mean()


def info_nce_logits_distance(features: torch.Tensor, n_views: int, temperature: float,
                              manifold: PoincareBall):
    """Hyperbolic-distance InfoNCE (hyper=True branch, verbatim logic)."""
    device = features.device
    b_ = int(0.5 * features.size(0))

    labels = torch.cat([torch.arange(b_) for _ in range(n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(device)

    dist_matrix = manifold.dist(features.unsqueeze(1), features.unsqueeze(0))
    similarity_matrix = -dist_matrix

    diag_mask = torch.eye(labels.shape[0], dtype=torch.bool, device=device)
    labels = labels[~diag_mask].view(labels.shape[0], -1)
    similarity_matrix_nodiag = similarity_matrix[~diag_mask].view(similarity_matrix.shape[0], -1)

    positives = similarity_matrix_nodiag[labels.bool()].view(labels.shape[0], -1)
    negatives = similarity_matrix_nodiag[~labels.bool()].view(similarity_matrix_nodiag.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    out_labels = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
    logits = logits / temperature
    return logits, out_labels, dist_matrix


def check_embedding_norm_vs_boundary(z: torch.Tensor, curvature: float) -> dict:
    """
    Mirrors the `boundary (1/sqrt(c))` logging in run_category_discovery_evaluation.py.
    Points sitting close to the Poincare ball boundary is a distinct failure
    mode from H1 (overflow) or H2 (collapse): the loss can be finite and the
    points can be well-spread from EACH OTHER while still all hugging the
    boundary, which is where hyperbolic distance becomes numerically fragile
    and where the manifold's exp/log maps lose precision.
    """
    if not curvature or curvature <= 0:
        return {"boundary": float("nan"), "norm_p50_pct": float("nan"), "norm_p99_pct": float("nan"),
                "norm_max_pct": float("nan")}
    boundary = 1.0 / (curvature ** 0.5)
    norms = z.detach().norm(dim=-1)
    return {
        "boundary": boundary,
        "norm_p50_pct": (torch.quantile(norms, 0.50).item() / boundary) * 100,
        "norm_p99_pct": (torch.quantile(norms, 0.99).item() / boundary) * 100,
        "norm_max_pct": (norms.max().item() / boundary) * 100,
    }


# --------------------------------------------------------------------------
# lambda_distance schedule -- verbatim copy of CategoryDiscoveryLoss._lambda_distance
# --------------------------------------------------------------------------

def compute_lambda_distance(epoch: int, hyper_start_epoch: int, hyper_end_epoch: int,
                             hyper_max_weight: float) -> float:
    denom = (hyper_end_epoch - 1) - (hyper_start_epoch - 1)
    ld = (epoch - (hyper_start_epoch - 1)) / max(denom, 1e-8)
    ld = max(0.0, min(1.0, ld))
    return ld * hyper_max_weight


def get_loss_hyperparams(cfg: DictConfig) -> dict:
    """Reads CategoryDiscoveryLoss's hyperparameters from this experiment's
    own resolved config, falling back to the class's __init__ defaults for
    anything missing (e.g. an older config saved before a field existed)."""
    params = {}
    for key, default in _LOSS_DEFAULTS.items():
        params[key] = OmegaConf.select(cfg, f"loss.{key}", default=default)

    # Mirror CategoryDiscoveryLoss's fallback
    if params["distance_temperature"] is None:
        params["distance_temperature"] = params["temperature"]
    if params["distance_sup_temperature"] is None:
        params["distance_sup_temperature"] = params["sup_temperature"]
    return params


# --------------------------------------------------------------------------
# Config + checkpoint loading
# --------------------------------------------------------------------------

def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")


def resolve_model_path(rel_or_abs_path: str) -> Path:
    p = Path(rel_or_abs_path)
    if p.exists():
        return p
    return PROJECT_ROOT / rel_or_abs_path


def load_experiment_config(display_name: str, model_path: Path) -> Optional[DictConfig]:
    register_custom_resolvers()

    if not model_path.exists():
        logger.error(f"[{display_name}] Model not found: {model_path}")
        return None

    stage_root = model_path.parent.parent.parent
    config_path = stage_root / ".hydra" / "config.yaml"

    if not config_path.exists():
        logger.warning(f"[{display_name}] Config not found at {config_path}, searching parent folder...")
        config_search = list(stage_root.glob("config.yaml"))
        if config_search:
            config_path = config_search[0]
        else:
            logger.error(f"[{display_name}] Could not find config.yaml for model {model_path}")
            return None

    logger.info(f"[{display_name}] Using config: {config_path}")
    cfg = OmegaConf.load(config_path)
    for _ in range(2):  # two-pass resolve for nested interpolations
        try:
            OmegaConf.resolve(cfg)
        except Exception as e:
            logger.warning(f"[{display_name}] Resolution partially failed: {e}")

    # Nest augmentations in case the config has flattened values
    if "augmentations" in cfg and "parameters" not in cfg.augmentations:
        params = {k: v for k, v in cfg.augmentations.items() if k not in ["name", "_transform_class_"]}
        aug_dict = OmegaConf.to_container(cfg.augmentations, resolve=True)
        cfg.augmentations = OmegaConf.create({
            "name": aug_dict.get("name"),
            "_transform_class_": aug_dict.get("_transform_class_"),
            "parameters": params,
        })

    seed_all(cfg.seed)
    return cfg


def build_model_and_load_checkpoint(display_name: str, cfg: DictConfig, model_path: Path,
                                     device: torch.device) -> Tuple[Optional[nn.Module], Optional[int]]:
    """Returns (model, checkpoint_epoch). checkpoint_epoch is None if the
    checkpoint didn't store one."""
    model = build_model_cd(cfg)

    logger.info(f"[{display_name}] Loading weight matrices onto device storage space...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    for p in model.parameters():
        p.requires_grad = False

    checkpoint_epoch = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    return model, checkpoint_epoch


# --------------------------------------------------------------------------
# Train-time minibatches (2 augmented views for unlabeled, 1 for labeled)
# --------------------------------------------------------------------------

def _move_to_device(batch, device: torch.device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: _move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, list):
        return [_move_to_device(v, device) for v in batch]
    return batch


def build_train_loader(cfg: DictConfig):
    cfg_aug = OmegaConf.load("config/augmentations/normal.yaml")
    cfg_aug.update({"data": {"image_size": cfg.data.image_size}})
    train_aug_labeled = NormalAugmentations(**cfg_aug.parameters, two_views=False)

    cfg_aug = OmegaConf.load("config/augmentations/oct_heavy.yaml")
    cfg_aug.update({"data": {"image_size": cfg.data.image_size}})
    train_aug_unlabeled = OCTHeavyAugmentations(**cfg_aug.parameters, two_views=True)

    test_aug = TestTransform(image_size=cfg.data.image_size, two_views=False)

    nineclasses_loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory, train_transform=None, test_transform=test_aug,
    )
    kermany_loader = KermanyDatasetLoader(
        batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory, train_transform=None, test_transform=test_aug,
        seed=cfg.seed,
    )
    cd_loader = OCTCategoryDiscoveryLoader(
        nineclasses_builder=nineclasses_loader,
        kermany_builder=kermany_loader,
        train_transform_labeled=train_aug_labeled,
        train_transform_unlabeled=train_aug_unlabeled,
        test_transform=test_aug,
        seed=cfg.seed,
    )
    return cd_loader.build_joint_train_loader()


def fetch_batches(joint_train_loader, device: torch.device, n_batches: int = N_BATCHES) -> List[dict]:
    return [_move_to_device(b, device) for b in itertools.islice(joint_train_loader, n_batches)]


def forward_batches_through_model(model: nn.Module, batches: List[dict]):
    for i, batch in enumerate(batches):
        labeled_batch = batch["labeled"]
        unlabeled_batch = batch["unlabeled"]

        x_l = labeled_batch["img"]
        y_l = labeled_batch["label"]
        x_u1 = unlabeled_batch["img"][0]
        x_u2 = unlabeled_batch["img"][1]

        with torch.no_grad():
            emb_l = model(x_l)["embeddings"]
            emb_u1 = model(x_u1)["embeddings"]
            emb_u2 = model(x_u2)["embeddings"]

        z1 = torch.cat([emb_l, emb_u1], dim=0).detach().clone().requires_grad_(True)
        z2 = torch.cat([emb_l, emb_u2], dim=0).detach().clone().requires_grad_(True)

        mask_lab = torch.zeros(z1.size(0), dtype=torch.bool, device=z1.device)
        mask_lab[: x_l.size(0)] = True

        tag = f"minibatch_{i + 1} (B_l={x_l.size(0)}, B_u={x_u1.size(0)})"
        yield z1, z2, y_l, mask_lab, tag


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------

def check_nan_inf(name: str, t: torch.Tensor) -> bool:
    ok = torch.isfinite(t).all().item()
    if not ok:
        n_nan = torch.isnan(t).sum().item()
        n_inf = torch.isinf(t).sum().item()
        print(f"    [OVERFLOW]  {name}: nan={n_nan} inf={n_inf} shape={tuple(t.shape)}")
    return ok


def check_repeated_numbers(sim: torch.Tensor, decimals: int = 4) -> dict:
    off_diag = sim[~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)]
    rounded = torch.round(off_diag * (10 ** decimals)) / (10 ** decimals)
    values, counts = torch.unique(rounded, return_counts=True)
    top_idx = torch.argmax(counts)
    dominant_value = values[top_idx].item()
    dominant_frac = (counts[top_idx] / off_diag.numel()).item()

    return {
        "n_unique_values": values.numel(),
        "n_total_values": off_diag.numel(),
        "dominant_value": dominant_value,
        "dominant_value_fraction": dominant_frac,
        "sim_std": off_diag.std().item(),
        "sim_min": off_diag.min().item(),
        "sim_max": off_diag.max().item(),
    }


def run_batch_diagnosis(z1, z2, labeled_targets, mask_lab, tag,
                         temperature: float, sup_temperature: float,
                         sup_con_weight: float, n_views: int,
                         lambda_distance: Optional[float]):
    print(f"\n  {'-' * 66}\n  {tag}\n  {'-' * 66}")

    features = torch.cat([z1, z2], dim=0)

    logits, targets, sim_matrix = info_nce_logits_angle(features, n_views=n_views, temperature=temperature)

    f1_lab, f2_lab = z1[mask_lab], z2[mask_lab]
    sup_feats = torch.cat([f1_lab.unsqueeze(1), f2_lab.unsqueeze(1)], dim=1)
    sup_loss_fn = SupConLossAngle(temperature=sup_temperature)
    sup_loss = sup_loss_fn(sup_feats, labels=labeled_targets)

    unsup_loss = nn.CrossEntropyLoss()(logits, targets)
    loss_angle = (1.0 - sup_con_weight) * unsup_loss + sup_con_weight * sup_loss

    # H1: numerical overflow
    all_finite = True
    all_finite &= check_nan_inf("z1", z1)
    all_finite &= check_nan_inf("z2", z2)
    all_finite &= check_nan_inf("similarity_matrix", sim_matrix)
    all_finite &= check_nan_inf("infonce_logits", logits)
    all_finite &= check_nan_inf("exp(infonce_logits)", torch.exp(logits))
    all_finite &= check_nan_inf("unsup_loss", unsup_loss)
    all_finite &= check_nan_inf("sup_loss", sup_loss)

    # H2: repeated numbers / collapse
    stats = check_repeated_numbers(sim_matrix)
    collapsed = stats["dominant_value_fraction"] > 0.5 or stats["sim_std"] < 1e-3

    # Gradient check -- ISOLATED (loss_angle backprop'd at weight=1, as if it
    # were the only loss term). This is the H1/H2 probe.
    grad_norm = 0.0
    try:
        loss_angle.backward()
        grad_norm = z1.grad.norm().item() if z1.grad is not None else 0.0
    except RuntimeError as e:
        logger.warning(f"backward() failed for '{tag}': {e}")

    # H3: WEIGHTED contribution actually seen during real training.
    # Gradient is linear in scalar multiples: d/dz[(1-ld)*L] = (1-ld) * dL/dz,
    # so no extra backward pass is needed -- just scale.
    angle_weight = None
    weighted_grad_norm = None
    weighted_loss_angle = None
    if lambda_distance is not None:
        angle_weight = 1.0 - lambda_distance
        weighted_grad_norm = angle_weight * grad_norm
        weighted_loss_angle = angle_weight * loss_angle.item()

    print(f"    all_finite={all_finite}  collapsed={collapsed}  "
          f"isolated_grad_norm={grad_norm:.3e}  loss_angle={loss_angle.item():.4f}")
    print(f"    dominant_sim_value={stats['dominant_value']:.4f} "
          f"(covers {stats['dominant_value_fraction'] * 100:.1f}% of pairs)  sim_std={stats['sim_std']:.6f}")
    if lambda_distance is not None:
        print(f"    lambda_distance={lambda_distance:.4f}  angle_weight=(1-ld)={angle_weight:.4f}  "
              f"WEIGHTED_grad_norm={weighted_grad_norm:.3e}  weighted_loss_angle={weighted_loss_angle:.4f}")

    return {
        "loss_angle": loss_angle.item(),
        "all_finite": all_finite,
        "collapsed": collapsed,
        "grad_norm": grad_norm,
        "lambda_distance": lambda_distance,
        "angle_weight": angle_weight,
        "weighted_grad_norm": weighted_grad_norm,
        "weighted_loss_angle": weighted_loss_angle,
        **stats,
    }


def run_distance_branch_diagnosis(z1, z2, labeled_targets, mask_lab, tag,
                                   curvature: float, distance_temperature: float,
                                   distance_sup_temperature: float,
                                   sup_con_weight: float, n_views: int,
                                   lambda_distance: Optional[float]):
    
    """H4: same structure as run_batch_diagnosis, but for the hyperbolic
    distance branch (hyper=True), plus the boundary-proximity check."""
    manifold = PoincareBall(c=curvature)
    features = torch.cat([z1, z2], dim=0)

    logits, targets, dist_matrix = info_nce_logits_distance(
        features, n_views=n_views, temperature=distance_temperature, manifold=manifold
    )

    f1_lab, f2_lab = z1[mask_lab], z2[mask_lab]
    sup_feats = torch.cat([f1_lab.unsqueeze(1), f2_lab.unsqueeze(1)], dim=1)
    sup_loss_fn = SupConLossDistance(manifold=manifold, temperature=distance_sup_temperature)
    sup_loss = sup_loss_fn(sup_feats, labels=labeled_targets)

    unsup_loss = nn.CrossEntropyLoss()(logits, targets)
    loss_distance = (1.0 - sup_con_weight) * unsup_loss + sup_con_weight * sup_loss

    all_finite = True
    all_finite &= check_nan_inf("z1", z1)
    all_finite &= check_nan_inf("z2", z2)
    all_finite &= check_nan_inf("dist_matrix", dist_matrix)
    all_finite &= check_nan_inf("infonce_logits", logits)
    all_finite &= check_nan_inf("unsup_loss", unsup_loss)
    all_finite &= check_nan_inf("sup_loss", sup_loss)

    # H2-equivalent for distance: near-duplicate PAIRWISE DISTANCES, not
    # similarities -- low std / one dominant distance value is still collapse.
    off_diag = dist_matrix[~torch.eye(dist_matrix.shape[0], dtype=torch.bool, device=dist_matrix.device)]
    dist_std = off_diag.std().item()
    collapsed = dist_std < 1e-3

    grad_norm = 0.0
    try:
        loss_distance.backward()
        grad_norm = z1.grad.norm().item() if z1.grad is not None else 0.0
    except RuntimeError as e:
        logger.warning(f"distance backward() failed for '{tag}': {e}")

    angle_weight = None if lambda_distance is None else 1.0 - lambda_distance
    weighted_grad_norm = None if lambda_distance is None else lambda_distance * grad_norm
    weighted_loss_distance = None if lambda_distance is None else lambda_distance * loss_distance.item()

    boundary_stats = check_embedding_norm_vs_boundary(z1, curvature)

    print(f"    [DISTANCE] all_finite={all_finite}  collapsed={collapsed}  "
          f"isolated_grad_norm={grad_norm:.3e}  loss_distance={loss_distance.item():.4f}  "
          f"pairwise_dist_std={dist_std:.4f}")
    print(f"    [DISTANCE] boundary={boundary_stats['boundary']:.3f}  "
          f"embed_norm_as_%%boundary: p50={boundary_stats['norm_p50_pct']:.1f}%% "
          f"p99={boundary_stats['norm_p99_pct']:.1f}%% max={boundary_stats['norm_max_pct']:.1f}%%")
    print(f"    [DISTANCE] using distance_temperature={distance_temperature}  "
      f"distance_sup_temperature={distance_sup_temperature}")
    if lambda_distance is not None:
        print(f"    [DISTANCE] lambda_distance={lambda_distance:.4f}  "
              f"WEIGHTED_grad_norm={weighted_grad_norm:.3e}  weighted_loss_distance={weighted_loss_distance:.4f}")

    return {
        "loss_distance": loss_distance.item(),
        "distance_all_finite": all_finite,
        "distance_collapsed": collapsed,
        "distance_grad_norm": grad_norm,
        "distance_weighted_grad_norm": weighted_grad_norm,
        "dist_std": dist_std,
        **{f"boundary_{k}": v for k, v in boundary_stats.items()},
    }


def test_no_nan_inf(experiment_name: str, results: List[dict]):
    for i, r in enumerate(results, start=1):
        assert r["all_finite"], (
            f"[{experiment_name}] minibatch_{i}: NaN/Inf detected in the angle-loss "
            f"pipeline -- this IS a real numerical-overflow bug, not just collapse."
        )
    print(f"  [PASS] test_no_nan_inf  ({experiment_name})")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def evaluate_angle_loss_for_experiment(display_name: str, model_path: str) -> Optional[List[dict]]:
    print(f"\n{'=' * 20} Diagnosing: {display_name} {'=' * 20}")

    model_path = resolve_model_path(model_path)

    cfg = load_experiment_config(display_name, model_path)
    if cfg is None:
        return None

    device = torch.device(cfg.device)

    model, checkpoint_epoch = build_model_and_load_checkpoint(display_name, cfg, model_path, device)
    if model is None:
        return None

    loss_hparams = get_loss_hyperparams(cfg)
    space = Space(cfg.space.name)
    curvature = OmegaConf.select(cfg, "space.curvature", default=None)
    total_epochs = OmegaConf.select(cfg, "trainer.epochs", default=None)

    lambda_distance = None
    if checkpoint_epoch is not None:
        lambda_distance = compute_lambda_distance(
            epoch=checkpoint_epoch,
            hyper_start_epoch=loss_hparams["hyper_start_epoch"],
            hyper_end_epoch=loss_hparams["hyper_end_epoch"],
            hyper_max_weight=loss_hparams["hyper_max_weight"],
        )
        epoch_fraction_str = (
            f"{checkpoint_epoch / total_epochs:.3f}" if total_epochs else "unknown (trainer.epochs missing)"
        )
        print(f"  checkpoint epoch={checkpoint_epoch} / trainer.epochs={total_epochs} "
              f"(fraction={epoch_fraction_str})  |  lambda_distance schedule: "
              f"start={loss_hparams['hyper_start_epoch']} end={loss_hparams['hyper_end_epoch']} "
              f"max={loss_hparams['hyper_max_weight']}  ->  ld(epoch)={lambda_distance:.4f}  "
              f"|  angle receives (1-ld)={1.0 - lambda_distance:.4f} of the real training gradient here")
    else:
        logger.warning(f"[{display_name}] checkpoint has no 'epoch' key -- cannot compute lambda_distance; "
                        f"H3 (scheduled-down weight) check will be skipped for this checkpoint.")

    joint_train_loader = build_train_loader(cfg)
    real_batches = fetch_batches(joint_train_loader, device=device, n_batches=N_BATCHES)

    results = []
    distance_results = []
    for z1, z2, labeled_targets, mask_lab, tag in forward_batches_through_model(model, real_batches):
        results.append(run_batch_diagnosis(
            z1, z2, labeled_targets, mask_lab, tag,
            temperature=loss_hparams["temperature"],
            sup_temperature=loss_hparams["sup_temperature"],
            sup_con_weight=loss_hparams["sup_con_weight"],
            n_views=loss_hparams["n_views"],
            lambda_distance=lambda_distance,
        ))

    # H4: distance-branch probe. Only meaningful for hyperbolic checkpoints --
    # for Euclidean/Spherical, `loss_distance` is a geometry mismatch (see
    # earlier discussion), so we still COMPUTE it there (the real loss does),
    # but flag rather than pretend "collapsed"/"boundary" are meaningful.
    if space == Space.HYPERBOLIC and curvature:
        for z1, z2, labeled_targets, mask_lab, tag in forward_batches_through_model(model, real_batches):
            distance_results.append(run_distance_branch_diagnosis(
                z1, z2, labeled_targets, mask_lab, tag,
                curvature=curvature,
                distance_temperature=loss_hparams["distance_temperature"],
                distance_sup_temperature=loss_hparams["distance_sup_temperature"],
                sup_con_weight=loss_hparams["sup_con_weight"],
                n_views=loss_hparams["n_views"],
                lambda_distance=lambda_distance,
            ))
    else:
        print(f"  [DISTANCE] skipped -- space={space.value} (H4 only meaningful for hyperbolic checkpoints)")

    try:
        test_no_nan_inf(display_name, results)
    except AssertionError as e:
        print(f"  [FAIL] {e}")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return results, distance_results


def _classify_status(results: List[dict]) -> str:
    all_finite = all(r["all_finite"] for r in results)
    if not all_finite:
        return "OVERFLOW"

    any_collapsed = any(r["collapsed"] for r in results)
    if any_collapsed:
        return "COLLAPSED"

    angle_weights = [r["angle_weight"] for r in results if r["angle_weight"] is not None]
    if angle_weights and (sum(angle_weights) / len(angle_weights)) < 0.1:
        return "LOW_ANGLE_WEIGHT"  # H3: angle looks healthy in isolation but is ~unweighted in real training

    return "OK"


def _classify_distance_status(distance_results: List[dict]) -> str:
    if not distance_results:
        return "N/A"
    if not all(r["distance_all_finite"] for r in distance_results):
        return "OVERFLOW"
    if any(r["distance_collapsed"] for r in distance_results):
        return "COLLAPSED"
    max_p99 = max(r["boundary_norm_p99_pct"] for r in distance_results)
    if max_p99 > 90:
        return "NEAR_BOUNDARY"  # H4: embeddings hugging the Poincare ball edge
    return "OK"


def main():
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    all_results: Dict[str, Optional[List[dict]]] = {}
    all_distance_results: Dict[str, Optional[List[dict]]] = {}

    for display_name, model_path in EXPERIMENTS_TO_EVAL.items():
        try:
            results, distance_results = evaluate_angle_loss_for_experiment(display_name, model_path)
            all_results[display_name] = results
            all_distance_results[display_name] = distance_results
        except Exception as e:
            logger.exception(f"[{display_name}] Failed: {e}")
            all_results[display_name] = None
            all_distance_results[display_name] = None

    print(f"\n{'=' * 105}\nCOMPARATIVE SUMMARY  (loss/angle diagnostics, 2 real minibatches per checkpoint)\n{'=' * 105}")
    header = (f"{'experiment':<28} {'status':<17} {'loss_angle':>10} {'isolated_grad':>13} "
              f"{'ld':>7} {'angle_wt':>9} {'weighted_grad':>13} {'dom_sim_frac':>13}")
    print(header)
    print("-" * len(header))
    for display_name, results in all_results.items():
        if not results:
            print(f"{display_name:<28} {'SKIPPED':<17}")
            continue

        avg_loss = sum(r["loss_angle"] for r in results) / len(results)
        avg_grad = sum(r["grad_norm"] for r in results) / len(results)
        avg_dom_frac = sum(r["dominant_value_fraction"] for r in results) / len(results)

        lds = [r["lambda_distance"] for r in results if r["lambda_distance"] is not None]
        wts = [r["angle_weight"] for r in results if r["angle_weight"] is not None]
        wgs = [r["weighted_grad_norm"] for r in results if r["weighted_grad_norm"] is not None]
        avg_ld = sum(lds) / len(lds) if lds else float("nan")
        avg_wt = sum(wts) / len(wts) if wts else float("nan")
        avg_wg = sum(wgs) / len(wgs) if wgs else float("nan")

        status = _classify_status(results)
        print(f"{display_name:<28} {status:<17} {avg_loss:>10.4f} {avg_grad:>13.3e} "
              f"{avg_ld:>7.3f} {avg_wt:>9.3f} {avg_wg:>13.3e} {avg_dom_frac:>13.2f}")

    print(f"\n{'=' * 105}\nDISTANCE-BRANCH SUMMARY  (H4, hyperbolic checkpoints only)\n{'=' * 105}")
    header2 = (f"{'experiment':<28} {'dist_status':<15} {'loss_distance':>13} {'isolated_grad':>13} "
               f"{'norm_p50%%':>11} {'norm_p99%%':>11} {'norm_max%%':>11}")
    print(header2)
    print("-" * len(header2))
    for display_name, distance_results in all_distance_results.items():
        if not distance_results:
            print(f"{display_name:<28} {'N/A':<15}")
            continue
        avg_loss_d = sum(r["loss_distance"] for r in distance_results) / len(distance_results)
        avg_grad_d = sum(r["distance_grad_norm"] for r in distance_results) / len(distance_results)
        avg_p50 = sum(r["boundary_norm_p50_pct"] for r in distance_results) / len(distance_results)
        avg_p99 = sum(r["boundary_norm_p99_pct"] for r in distance_results) / len(distance_results)
        avg_max = sum(r["boundary_norm_max_pct"] for r in distance_results) / len(distance_results)
        dist_status = _classify_distance_status(distance_results)
        print(f"{display_name:<28} {dist_status:<15} {avg_loss_d:>13.4f} {avg_grad_d:>13.3e} "
              f"{avg_p50:>10.1f}%% {avg_p99:>10.1f}%% {avg_max:>10.1f}%%")

    print("\n'OVERFLOW'         = genuine NaN/Inf (H1): fix temperature/LR/normalization.")
    print("'COLLAPSED'        = no overflow but embeddings collapsed (H2): loss_angle plateaus,")
    print("                     fix on the representation-learning side (temperature, LR, view")
    print("                     diversity, projector).")
    print("'LOW_ANGLE_WEIGHT' = no overflow, no collapse, ISOLATED gradient is healthy -- but at")
    print("                     this checkpoint's epoch, `angle_weight=(1-ld)` has decayed near 0")
    print("                     (H3). The real training loop was barely optimizing loss_angle by")
    print("                     this point; a stuck/rising angle curve is EXPECTED, not a bug.")
    print("                     Compare 'isolated_grad' (healthy) vs 'weighted_grad' (~0) above.")
    print("'OK'               = none of H1/H2/H3 explain a stuck loss on these batches.")
    print("'NEAR_BOUNDARY'    = H4: p99 embedding norm sits above 90% of the Poincare ball")
    print("                     boundary (1/sqrt(c)). Hyperbolic distance/exp/log maps become")
    print("                     numerically fragile here -- matches large sup_distance spikes.")


if __name__ == "__main__":
    main()