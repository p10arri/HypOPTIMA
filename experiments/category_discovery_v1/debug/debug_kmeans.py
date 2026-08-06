"""
debug_kmeans.py

Standalone forensic script for GeometricKMeans / GeometricSemiSupKMeans.
Not part of the training loop -- run manually, e.g.:

    python -m experiments.category_discovery_v1.src.debug_kmeans

All tests are self-contained (no shared/leaked state between tests) and
isolated per space where relevant, so one failure never hides another
test's results.

Covers:
  Test 1  - fit_mix output shapes and types (Euclidean)
  Test 2  - labeled rows come first and keep their targets
  Test 3  - recovers well-separated blobs across spaces
  Test 4  - reference call signature kwargs are swallowed
  Test 5  - degenerate case: tiny labeled set
  Test 6  - centroids respect each space's geometric constraints
  Test 7  - curvature plumbed to hyperbolic, dropped elsewhere
  Test 8  - known centers: semi-sup recovers designed cluster locations
  Test 9  - hierarchical dummy data: fully unsupervised recovery
  Test 10 - semi-sup hierarchical seed/probe/new, mirrors cd_evaluator.py
  Test 11 - seeding determinism
  Test 12 - multi-restart (n_init=5) should match-or-beat n_init=1
  Test 13 - regression guard for the CUDA-generator device bug
  Test 14 - pinned old-class centroid drift (seed-only vs converged)
  Test 15 - frechet_clip_norm sweep: does it reduce hyperbolic drift?
"""
from __future__ import annotations

import sys
import math
import numpy as np
import torch
from loguru import logger
from scipy.optimize import linear_sum_assignment
from geoopt.manifolds import PoincareBall

from experiments.category_discovery_v1.src.kmeans import (
    GeometricKMeans,
    GeometricSemiSupKMeans,
    EuclideanKMeans,
    SphericalKMeans,
    HyperbolicKMeans,
)
from src.utils.enums import Space

logger.remove()
logger.add(sys.stdout, level="INFO")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================================================
# Shared data generators / helpers
# ==========================================================================

def _make_blobs(k, d, n_per, sep=5.0, space=Space.EUCLIDEAN, c=0.05, seed=0):
    """Create k well-separated gaussian blobs; returns feats, true labels."""
    rng = np.random.default_rng(seed)
    feats, labels = [], []
    for cls in range(k):
        center = np.zeros(d, dtype=np.float32)
        center[cls % d] = sep * (cls + 1)
        pts = center + rng.standard_normal((n_per, d)).astype(np.float32) * 0.3
        feats.append(pts)
        labels.append(np.full(n_per, cls, dtype=np.int64))
    feats = np.concatenate(feats, axis=0)
    labels = np.concatenate(labels, axis=0)

    if space == Space.SPHERICAL:
        feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    elif space == Space.HYPERBOLIC:
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
        max_r = (1.0 / math.sqrt(c)) * 0.9
        feats = feats / norms * np.tanh(norms) * max_r
    return feats.astype(np.float32), labels


def _make_hierarchical_blobs(
    n_parents: int, n_children_per_parent: int, n_per_child: int, d: int,
    parent_sep: float = 8.0, child_sep: float = 1.5, child_jitter: float = 0.25,
    space: Space = Space.EUCLIDEAN, c: float = 0.05, seed: int = 0,
):
    """
    Two-level hierarchical synthetic data:
      - n_parents 'coarse' clusters, well separated (parent_sep apart)
      - each parent has n_children_per_parent 'fine' sub-clusters, offset by
        child_sep from the parent center (child_sep << parent_sep, so that
        children of the SAME parent are much closer to each other than to
        children of a DIFFERENT parent -- this IS the hierarchical structure)
      - n_per_child points sampled as gaussian jitter around each child center

    fine_id convention: fine_id // n_children_per_parent == parent id.

    Returns:
      feats: (N, d) float32, projected into `space`
      fine_labels: (N,) int64 -- the actual leaf classes a GCD method must recover
      parent_labels: (N,) int64 -- ground-truth parent of each point, used only
                     for hierarchical-consistency diagnostics (never fed to
                     any clustering algorithm)
    """
    rng = np.random.default_rng(seed)
    feats, fine_labels, parent_labels = [], [], []
    fine_id = 0
    for p in range(n_parents):
        parent_center = np.zeros(d, dtype=np.float32)
        parent_center[p % d] = parent_sep * (p + 1)
        for ch in range(n_children_per_parent):
            child_dir = rng.standard_normal(d).astype(np.float32)
            child_dir /= (np.linalg.norm(child_dir) + 1e-9)
            child_center = parent_center + child_sep * child_dir
            pts = child_center + rng.standard_normal((n_per_child, d)).astype(np.float32) * child_jitter
            feats.append(pts)
            fine_labels.append(np.full(n_per_child, fine_id, dtype=np.int64))
            parent_labels.append(np.full(n_per_child, p, dtype=np.int64))
            fine_id += 1

    feats = np.concatenate(feats, axis=0)
    fine_labels = np.concatenate(fine_labels, axis=0)
    parent_labels = np.concatenate(parent_labels, axis=0)

    if space == Space.SPHERICAL:
        feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    elif space == Space.HYPERBOLIC:
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
        max_r = (1.0 / math.sqrt(c)) * 0.9
        feats = feats / norms * np.tanh(norms) * max_r

    return feats.astype(np.float32), fine_labels, parent_labels


def _cluster_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        w[p, t] += 1
    row, col = linear_sum_assignment(w.max() - w)
    mapping = {r: c for r, c in zip(row, col)}
    matched = np.array([mapping[p] for p in y_pred])
    return float(np.mean(matched == y_true))


def _hungarian_map(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        w[p, t] += 1
    row, col = linear_sum_assignment(w.max() - w)
    return {r: c for r, c in zip(row, col)}


def _hierarchical_error_breakdown(y_true_fine, y_pred_matched, parent_of_fine):
    """
    Among misclassified points, what fraction were assigned to a fine label
    whose TRUE parent matches the point's own true parent ('sibling' mistake)
    vs a different parent entirely ('cross-hierarchy' mistake)? Chance level
    is (n_children_per_parent - 1) / (K - 1).
    """
    wrong = y_pred_matched != y_true_fine
    if not np.any(wrong):
        return 1.0, 0
    true_parent = parent_of_fine[y_true_fine[wrong]]
    pred_parent = parent_of_fine[y_pred_matched[wrong]]
    sibling_rate = float(np.mean(true_parent == pred_parent))
    return sibling_rate, int(wrong.sum())

def _log_new_class_confusion(fine_labels, y_matched, new_mask, space, n_children_per_parent):
    """
    For each TRUE fine class among the "new" (unlabeled, novel-parent) points,
    show the distribution of predicted (Hungarian-matched) labels it actually
    received. Flags any true class whose majority vote landed on a DIFFERENT
    class -- i.e. a whole sub-cluster effectively absorbed into a neighbor.

    This is informational only (no assertion) -- it exists to distinguish two
    very different explanations for a persistent, non-1.0 "new" accuracy:
      (a) the SAME class pair gets merged every run/space -> likely a genuine
          separability limit in this synthetic draw (e.g. the nonlinear
          sphere/ball projection compressed two children close together),
          not a clustering bug.
      (b) a DIFFERENT class gets merged each time -> more consistent with
          leftover initialization sensitivity, worth investigating further.
    """
    new_classes = np.unique(fine_labels[new_mask])
    logger.info(f"  [{space.value}] per-class confusion among 'new' points:")
    flagged = []
    for cls in new_classes:
        cls_mask = new_mask & (fine_labels == cls)
        preds = y_matched[cls_mask]
        vals, counts = np.unique(preds, return_counts=True)
        order = np.argsort(-counts)
        vals, counts = vals[order], counts[order]
        dist_str = ", ".join(f"{int(v)}:{int(c)}" for v, c in zip(vals, counts))
        majority_pred = int(vals[0])
        total = len(preds)
        is_correct_majority = (majority_pred == cls)
        marker = "" if is_correct_majority else "  <-- MERGED"
        logger.info(
            f"      true_class={int(cls):>2} (n={total:>3}) -> predicted: {dist_str}{marker}"
        )
        if not is_correct_majority:
            flagged.append((int(cls), majority_pred, int(counts[0]), total))

    if flagged:
        for true_cls, merged_into, n_merged, total in flagged:
            true_parent = true_cls // n_children_per_parent
            merged_parent = merged_into // n_children_per_parent
            same_parent = "same parent (sibling)" if true_parent == merged_parent else "DIFFERENT parent"
            logger.info(
                f"      -> class {true_cls} mostly ({n_merged}/{total}) absorbed into "
                f"class {merged_into} [{same_parent}]"
            )
    else:
        logger.info("      no majority-merged classes — all 'new' classes correctly separated")
    return flagged

def _geometry_seed_reference(space, feats_subset, curvature=0.05, device="cpu"):
    """
    Proper per-space "one-shot mean" reference. Flat average for Euclidean,
    renormalized average for Spherical, and a real Frechet-mean solve for
    Hyperbolic -- NOT a flat average, since the real algorithm never
    flat-averages and comparing a Frechet-mean result against a flat-mean
    baseline would conflate "geometry difference between mean types" with
    "contamination from misassigned points".
    """
    if space == Space.EUCLIDEAN:
        return feats_subset.mean(axis=0)
    elif space == Space.SPHERICAL:
        m = feats_subset.mean(axis=0)
        return m / (np.linalg.norm(m) + 1e-9)
    elif space == Space.HYPERBOLIC:
        manifold = PoincareBall(c=curvature)
        X = torch.tensor(feats_subset, dtype=torch.float32, device=device)
        mu = X[0].clone()
        for _ in range(10):
            tangent = manifold.logmap(mu.unsqueeze(0), X)
            grad = tangent.mean(dim=0)
            mu_next = manifold.projx(manifold.expmap(mu, grad))
            shift = manifold.dist(mu.unsqueeze(0), mu_next.unsqueeze(0)).mean()
            mu = mu_next
            if shift.item() < 1e-5:
                break
        return mu.cpu().numpy()


def _geometry_distance(space, a, b, curvature=0.05, device="cpu"):
    """
    Drift measured in each space's OWN native distance (the metric that
    actually determines cluster assignment), not raw ambient-coordinate L2.
    """
    if space == Space.EUCLIDEAN:
        return float(np.linalg.norm(a - b))
    elif space == Space.SPHERICAL:
        a_n = a / (np.linalg.norm(a) + 1e-9)
        b_n = b / (np.linalg.norm(b) + 1e-9)
        return float(1.0 - np.dot(a_n, b_n))
    elif space == Space.HYPERBOLIC:
        manifold = PoincareBall(c=curvature)
        ta = torch.tensor(a, dtype=torch.float32, device=device).unsqueeze(0)
        tb = torch.tensor(b, dtype=torch.float32, device=device).unsqueeze(0)
        return float(manifold.dist(ta, tb).item())


# ==========================================================================
# Test 1 -- fit_mix output shapes and types (Euclidean)
# ==========================================================================

def test_1_fit_mix_shapes():
    logger.info("=" * 60)
    logger.info("TEST 1 — fit_mix output shapes and types (Euclidean)")
    logger.info("=" * 60)

    K, D, N_PER = 4, 8, 40
    feats, labels = _make_blobs(K, D, N_PER, space=Space.EUCLIDEAN, seed=0)
    rng = np.random.default_rng(0)
    n_l = (K * N_PER) // 2
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]

    l_feats = torch.tensor(feats[l_idx])
    u_feats = torch.tensor(feats[u_idx])
    l_targets = torch.tensor(labels[l_idx])

    km = GeometricSemiSupKMeans(k=K, space=Space.EUCLIDEAN, max_iterations=50, device=DEVICE)
    km.fit_mix(u_feats, l_feats, l_targets)

    n_total = len(l_idx) + len(u_idx)
    assert isinstance(km.labels_, torch.Tensor), "labels_ must be a torch.Tensor"
    assert isinstance(km.cluster_centers_, torch.Tensor), "cluster_centers_ must be a torch.Tensor"
    assert km.labels_.shape[0] == n_total, f"labels_ len {km.labels_.shape[0]} != {n_total}"
    assert km.cluster_centers_.shape[0] == K, f"got {km.cluster_centers_.shape[0]} centers, expected {K}"
    logger.info(f"  labels_={tuple(km.labels_.shape)} centers={tuple(km.cluster_centers_.shape)} — OK")


# ==========================================================================
# Test 2 -- labeled rows come first and keep their targets
# ==========================================================================

def test_2_label_ordering():
    logger.info("=" * 60)
    logger.info("TEST 2 — labeled rows come first and keep their targets")
    logger.info("=" * 60)

    K, D, N_PER = 4, 8, 40
    feats, labels = _make_blobs(K, D, N_PER, space=Space.EUCLIDEAN, seed=0)
    rng = np.random.default_rng(0)
    n_l = (K * N_PER) // 2
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]

    l_feats = torch.tensor(feats[l_idx])
    u_feats = torch.tensor(feats[u_idx])
    l_targets = torch.tensor(labels[l_idx])

    km = GeometricSemiSupKMeans(k=K, space=Space.EUCLIDEAN, max_iterations=50, device=DEVICE)
    km.fit_mix(u_feats, l_feats, l_targets)

    labeled_part = km.labels_[: len(l_idx)].cpu().numpy()
    assert np.array_equal(labeled_part, l_targets.cpu().numpy()), \
        "labeled rows were not pinned to their ground-truth clusters"
    logger.info("  labeled rows pinned to ground-truth clusters — OK")


# ==========================================================================
# Test 3 -- recovers well-separated blobs across spaces
# ==========================================================================

def test_3_recovers_separated_blobs():
    logger.info("=" * 60)
    logger.info("TEST 3 — recovers well-separated blobs across spaces")
    logger.info("=" * 60)

    K, D, N_PER = 4, 8, 40
    rng = np.random.default_rng(0)
    n_l = (K * N_PER) // 2

    failed_spaces = []
    for space in [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]:
        try:
            feats, labels = _make_blobs(K, D, N_PER, space=space, seed=0)
            perm = rng.permutation(len(feats))
            l_idx, u_idx = perm[:n_l], perm[n_l:]
            l_feats = torch.tensor(feats[l_idx])
            u_feats = torch.tensor(feats[u_idx])
            l_targets = torch.tensor(labels[l_idx])

            km = GeometricSemiSupKMeans(k=K, space=space, curvature=0.05, max_iterations=100, device=DEVICE)
            km.fit_mix(u_feats, l_feats, l_targets)

            y_true = np.concatenate([labels[l_idx], labels[u_idx]])
            acc = _cluster_acc(y_true, km.labels_.cpu().numpy())
            logger.info(f"  [{space.value}] cluster_acc={acc:.4f}")
            if acc <= 0.9:
                failed_spaces.append((space.value, f"acc={acc:.4f}"))
        except Exception as e:
            logger.error(f"  [{space.value}] raised: {e!r}")
            failed_spaces.append((space.value, repr(e)))

    assert not failed_spaces, f"blob recovery failed for: {failed_spaces}"
    logger.info("  all spaces recover well-separated blobs — OK")


# ==========================================================================
# Test 4 -- reference call signature kwargs are swallowed
# ==========================================================================

def test_4_reference_kwargs_swallowed():
    logger.info("=" * 60)
    logger.info("TEST 4 — reference call signature kwargs are swallowed")
    logger.info("=" * 60)

    K, D, N_PER = 4, 8, 40
    feats, labels = _make_blobs(K, D, N_PER, space=Space.HYPERBOLIC, seed=0)
    rng = np.random.default_rng(0)
    n_l = (K * N_PER) // 2
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]
    l_feats = torch.tensor(feats[l_idx])
    u_feats = torch.tensor(feats[u_idx])
    l_targets = torch.tensor(labels[l_idx])

    km = GeometricSemiSupKMeans(
        k=K, space=Space.HYPERBOLIC, curvature=0.05, max_iterations=10,
        device=DEVICE, cluster_size=10, tolerance=1e-4, init="k-means++",
        random_state=0, n_jobs=1, pairwise_batch_size=128,
        mode=None, protos=None,
    )
    km.fit_mix(u_feats, l_feats, l_targets)
    logger.info("  extra kwargs accepted without error — OK")


# ==========================================================================
# Test 5 -- degenerate case: tiny labeled set
# ==========================================================================

def test_5_degenerate_tiny_labeled_set():
    logger.info("=" * 60)
    logger.info("TEST 5 — degenerate case: tiny labeled set")
    logger.info("=" * 60)

    K, D, N_PER = 4, 8, 40
    feats, labels = _make_blobs(K, D, N_PER, space=Space.EUCLIDEAN, seed=0)
    rng = np.random.default_rng(0)
    n_l = (K * N_PER) // 2
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]
    l_feats = torch.tensor(feats[l_idx])
    u_feats = torch.tensor(feats[u_idx])
    l_targets = torch.tensor(labels[l_idx])

    km = GeometricSemiSupKMeans(k=K, space=Space.EUCLIDEAN, max_iterations=20, device=DEVICE)
    km.fit_mix(u_feats, l_feats[:1], l_targets[:1])
    assert km.labels_.shape[0] == len(u_feats) + 1
    assert torch.isfinite(km.cluster_centers_).all(), "non-finite centers"
    logger.info("  single labeled sample handled — OK")


# ==========================================================================
# Test 6 -- centroids respect each space's geometric constraints
# ==========================================================================

def test_6_space_specific_centroid_geometry():
    logger.info("=" * 60)
    logger.info("TEST 6 — centroids respect each space's geometric constraints")
    logger.info("=" * 60)

    K, D, N_PER = 4, 8, 40
    rng = np.random.default_rng(0)
    n_l = (K * N_PER) // 2

    # EUCLIDEAN: centroids are unconstrained arithmetic means
    feats, labels = _make_blobs(K, D, N_PER, space=Space.EUCLIDEAN, seed=0)
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]
    km = GeometricSemiSupKMeans(k=K, space=Space.EUCLIDEAN, max_iterations=100, device=DEVICE)
    km.fit_mix(torch.tensor(feats[u_idx]), torch.tensor(feats[l_idx]), torch.tensor(labels[l_idx]))
    c = km.cluster_centers_.cpu().numpy()
    assert c.shape == (K, D)
    assert np.isfinite(c).all(), "euclidean centroids non-finite"
    assert isinstance(km._km.kmeans, EuclideanKMeans)
    logger.info(f"  [euclidean] centers shape={c.shape}, finite, unconstrained norm — OK")

    # SPHERICAL: every centroid must lie on the unit sphere
    feats, labels = _make_blobs(K, D, N_PER, space=Space.SPHERICAL, seed=0)
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]
    km = GeometricSemiSupKMeans(k=K, space=Space.SPHERICAL, max_iterations=100, device=DEVICE)
    km.fit_mix(torch.tensor(feats[u_idx]), torch.tensor(feats[l_idx]), torch.tensor(labels[l_idx]))
    c = km.cluster_centers_.cpu().numpy()
    norms = np.linalg.norm(c, axis=1)
    assert isinstance(km._km.kmeans, SphericalKMeans)
    assert np.allclose(norms, 1.0, atol=1e-4), f"spherical centroids not unit-norm: {norms}"
    logger.info(f"  [spherical] all centroid norms ≈ 1.0 (max dev={np.abs(norms-1).max():.2e}) — OK")

    # HYPERBOLIC: every centroid must lie strictly inside the Poincare ball
    C_CURV = 0.05
    feats, labels = _make_blobs(K, D, N_PER, space=Space.HYPERBOLIC, c=C_CURV, seed=0)
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]
    km = GeometricSemiSupKMeans(k=K, space=Space.HYPERBOLIC, curvature=C_CURV, max_iterations=100, device=DEVICE)
    km.fit_mix(torch.tensor(feats[u_idx]), torch.tensor(feats[l_idx]), torch.tensor(labels[l_idx]))
    c = km.cluster_centers_.cpu().numpy()
    norms = np.linalg.norm(c, axis=1)
    boundary = 1.0 / math.sqrt(C_CURV)
    assert isinstance(km._km.kmeans, HyperbolicKMeans)
    assert np.isfinite(c).all(), "hyperbolic centroids non-finite"
    assert (norms < boundary).all(), \
        f"hyperbolic centroids escaped the ball: max||c||={norms.max():.4f} >= {boundary:.4f}"
    logger.info(f"  [hyperbolic] all centroids inside ball (max||c||={norms.max():.4f} < {boundary:.4f}) — OK")


# ==========================================================================
# Test 7 -- curvature plumbed to hyperbolic, dropped elsewhere
# ==========================================================================

def test_7_curvature_plumbing():
    logger.info("=" * 60)
    logger.info("TEST 7 — curvature plumbed to hyperbolic, dropped elsewhere")
    logger.info("=" * 60)

    # GeometricSemiSupKMeans no longer builds `self._km` in __init__ -- it's
    # only created inside fit_mix (once per n_init restart). Run a real
    # fit_mix (with all classes represented in the labeled set, matching
    # Test 3's setup) before inspecting `_km`.
    K, D, N_PER = 4, 8, 40
    rng = np.random.default_rng(0)
    n_l = (K * N_PER) // 2

    feats, labels = _make_blobs(K, D, N_PER, space=Space.HYPERBOLIC, c=0.2, seed=0)
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]
    l_feats, u_feats, l_targets = torch.tensor(feats[l_idx]), torch.tensor(feats[u_idx]), torch.tensor(labels[l_idx])

    km_hyp = GeometricSemiSupKMeans(k=K, space=Space.HYPERBOLIC, curvature=0.2, max_iterations=10, device=DEVICE)
    km_hyp.fit_mix(u_feats, l_feats, l_targets)
    assert abs(km_hyp._km.kmeans.curvature - 0.2) < 1e-9, "hyperbolic curvature not set"

    feats_e, labels_e = _make_blobs(K, D, N_PER, space=Space.EUCLIDEAN, seed=0)
    l_feats_e, u_feats_e = torch.tensor(feats_e[l_idx]), torch.tensor(feats_e[u_idx])
    l_targets_e = torch.tensor(labels_e[l_idx])

    km_sph = GeometricSemiSupKMeans(k=K, space=Space.SPHERICAL, curvature=0.2, max_iterations=10, device=DEVICE)
    km_sph.fit_mix(u_feats_e, l_feats_e, l_targets_e)
    km_euc = GeometricSemiSupKMeans(k=K, space=Space.EUCLIDEAN, curvature=0.2, max_iterations=10, device=DEVICE)
    km_euc.fit_mix(u_feats_e, l_feats_e, l_targets_e)

    assert not hasattr(km_sph._km.kmeans, "curvature"), "spherical should not carry curvature"
    assert not hasattr(km_euc._km.kmeans, "curvature"), "euclidean should not carry curvature"
    logger.info("  curvature forwarded to hyperbolic only — OK")


# ==========================================================================
# Test 8 -- known centers: semi-sup recovers designed cluster locations
# ==========================================================================

def test_8_known_centers_recovery():
    logger.info("=" * 60)
    logger.info("TEST 8 — clusters land at known, hand-placed centers")
    logger.info("=" * 60)

    rng = np.random.default_rng(0)

    def _blobs_at(centers, n_per, jitter=0.25):
        centers = np.asarray(centers, dtype=np.float32)
        K_, D_ = centers.shape
        feats, labels = [], []
        for cls in range(K_):
            pts = centers[cls] + rng.standard_normal((n_per, D_)).astype(np.float32) * jitter
            feats.append(pts)
            labels.append(np.full(n_per, cls, dtype=np.int64))
        return np.concatenate(feats), np.concatenate(labels), centers

    def _match_centers_to_truth(found, true_centers):
        cost = np.linalg.norm(found[:, None, :] - true_centers[None, :, :], axis=2)
        row, col = linear_sum_assignment(cost)
        return {int(r): int(c) for r, c in zip(row, col)}, cost

    KNOWN = np.array([
        [6.0, 0.0, 0.0, 0.0],
        [0.0, 6.0, 0.0, 0.0],
        [0.0, 0.0, 6.0, 0.0],
        [0.0, 0.0, 0.0, 6.0],
    ], dtype=np.float32)

    feats, labels, centers = _blobs_at(KNOWN, n_per=50)

    labeled_classes = {0, 1}
    is_labeled = np.array([lb in labeled_classes for lb in labels])
    keep = is_labeled & (rng.random(len(labels)) < 0.34)

    l_feats = torch.tensor(feats[keep])
    l_targets = torch.tensor(labels[keep])
    u_feats = torch.tensor(feats[~keep])

    km = GeometricSemiSupKMeans(k=4, space=Space.EUCLIDEAN, max_iterations=100, device=DEVICE)
    km.fit_mix(u_feats, l_feats, l_targets)
    found = km.cluster_centers_.cpu().numpy()

    mapping, cost = _match_centers_to_truth(found, centers)
    max_match_dist = max(cost[r, c] for r, c in mapping.items())
    assert max_match_dist < 1.0, f"a centroid landed far from every designed center: {max_match_dist:.3f}"

    discovered_truths = set(mapping.values())
    assert {2, 3}.issubset(discovered_truths), f"unlabeled classes not discovered; matched truths={discovered_truths}"

    for cls in labeled_classes:
        found_row = [r for r, c in mapping.items() if c == cls][0]
        expected = feats[labels == cls].mean(axis=0)
        dist = np.linalg.norm(found[found_row] - expected)
        assert dist < 0.6, f"labeled class {cls} centroid drifted: {dist:.3f}"

    logger.info(
        f"  all 4 centroids matched known centers (max dist={max_match_dist:.3f}); "
        f"unlabeled classes 2,3 discovered — OK"
    )


# ==========================================================================
# Test 9 -- fully unsupervised recovery of hierarchical structure
# ==========================================================================

def test_9_unsupervised_hierarchical_recovery():
    logger.info("=" * 60)
    logger.info("TEST 9 — hierarchical dummy data: fully unsupervised recovery")
    logger.info("=" * 60)

    N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER = 3, 3, 30, 8
    K_HIER = N_PARENTS * N_CHILDREN

    failed_spaces = []
    for space in [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]:
        try:
            feats, fine_labels, parent_labels = _make_hierarchical_blobs(
                N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER,
                parent_sep=8.0, child_sep=1.5, child_jitter=0.25, space=space, c=0.05,
            )
            km = GeometricKMeans(space=space, n_clusters=K_HIER, curvature=0.05, max_iter=100, device=DEVICE)
            km.fit(feats, y=None, seed=0)

            y_pred = km.labels_
            fine_acc = _cluster_acc(fine_labels, y_pred)

            mapping = _hungarian_map(fine_labels, y_pred)
            y_matched = np.array([mapping.get(p, p) for p in y_pred])
            sibling_rate, n_wrong = _hierarchical_error_breakdown(
                fine_labels, y_matched, parent_of_fine=(np.arange(K_HIER) // N_CHILDREN)
            )

            logger.info(
                f"  [{space.value}] fine_cluster_acc={fine_acc:.4f} | errors={n_wrong} | "
                f"sibling_error_rate={sibling_rate:.4f} "
                f"(chance level ≈ {(N_CHILDREN - 1) / (K_HIER - 1):.3f})"
            )
            if fine_acc <= 0.85:
                failed_spaces.append((space.value, f"fine_acc={fine_acc:.4f}"))
        except Exception as e:
            logger.error(f"  [{space.value}] raised: {e!r}")
            failed_spaces.append((space.value, repr(e)))

    assert not failed_spaces, f"hierarchical fine-grained recovery failed for: {failed_spaces}"
    logger.info("  all spaces recover fine-grained hierarchical clusters — OK")

def test_9b_unsupervised_hierarchical_recovery_multiseed():
    """
    Test 9 uses a single k-means++ init with NO restarts, so occasional
    below-threshold results are expected from stochastic init alone -- this
    doesn't necessarily indicate a bug. This variant runs several data seeds
    and reports the SPREAD, so a single bad draw doesn't get over-interpreted
    as a systematic problem. Informational only, no hard assertion.
    """
    logger.info("=" * 60)
    logger.info("TEST 9b — hierarchical recovery across multiple data seeds (single init each)")
    logger.info("=" * 60)

    N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER = 3, 3, 30, 8
    K_HIER = N_PARENTS * N_CHILDREN

    for space in [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]:
        accs = []
        for data_seed in range(5):
            feats, fine_labels, _ = _make_hierarchical_blobs(
                N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER,
                parent_sep=8.0, child_sep=1.5, child_jitter=0.25,
                space=space, c=0.05, seed=data_seed,
            )
            km = GeometricKMeans(space=space, n_clusters=K_HIER, curvature=0.05, max_iter=100, device=DEVICE)
            km.fit(feats, y=None, seed=0)
            accs.append(_cluster_acc(fine_labels, km.labels_))

        logger.info(
            f"  [{space.value}] single-init acc across 5 data seeds: "
            f"mean={np.mean(accs):.4f} min={np.min(accs):.4f} max={np.max(accs):.4f} "
            f"({[f'{a:.3f}' for a in accs]})"
        )
# ==========================================================================
# Test 10 -- semi-sup hierarchical: seed/probe/new, mirrors cd_evaluator.py
# ==========================================================================

def test_10_semisup_hierarchical_seed_probe_new():
    logger.info("=" * 60)
    logger.info("TEST 10 — semi-sup hierarchical: seed/probe/new, GeometricSemiSupKMeans")
    logger.info("=" * 60)

    N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER = 3, 3, 30, 8
    K_HIER = N_PARENTS * N_CHILDREN

    failed_spaces = []
    for space in [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]:
        try:
            feats, fine_labels, parent_labels = _make_hierarchical_blobs(
                N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER,
                parent_sep=8.0, child_sep=1.5, child_jitter=0.25, space=space, c=0.05,
            )
            old_mask = parent_labels == 0
            new_mask = ~old_mask

            rng = np.random.default_rng(0)
            seed_mask = np.zeros(len(feats), dtype=bool)
            for cls in np.unique(fine_labels[old_mask]):
                cls_idx = np.where((fine_labels == cls) & old_mask)[0]
                n_seed = max(1, len(cls_idx) // 2)
                seed_idx = rng.choice(cls_idx, size=n_seed, replace=False)
                seed_mask[seed_idx] = True
            probe_mask = old_mask & ~seed_mask

            l_feats = torch.tensor(feats[seed_mask])
            l_targets = torch.tensor(fine_labels[seed_mask])
            u_feats = torch.tensor(feats[probe_mask | new_mask])

            semi_km = GeometricSemiSupKMeans(
                k=K_HIER, space=space, curvature=0.05, max_iterations=100, device=DEVICE, n_init=5,
            )
            semi_km.fit_mix(u_feats=u_feats, l_feats=l_feats, l_targets=l_targets, seed=0)

            y_pred = np.zeros(len(feats), dtype=np.int64)
            y_pred[seed_mask] = semi_km.labels_[:len(l_feats)].cpu().numpy()
            y_pred[probe_mask | new_mask] = semi_km.labels_[len(l_feats):].cpu().numpy()

            mapping = _hungarian_map(fine_labels, y_pred)
            y_matched = np.array([mapping.get(p, p) for p in y_pred])

            acc_seed = float(np.mean(y_matched[seed_mask] == fine_labels[seed_mask]))
            acc_probe = float(np.mean(y_matched[probe_mask] == fine_labels[probe_mask]))
            acc_new = float(np.mean(y_matched[new_mask] == fine_labels[new_mask]))

            logger.info(
                f"  [{space.value}] seed(pinned)={acc_seed:.4f} "
                f"probe(held-out old)={acc_probe:.4f} new={acc_new:.4f}"
            )

            # FIX: always log the per-class confusion breakdown for "new"
            # classes, not just on failure -- lets us directly compare which
            # class gets merged (or whether none does) across every space and
            # every run, to tell apart "same pair every time" (data geometry
            # limit) from "different pair each time" (still init-sensitive).
            if acc_new < 1.0:
                _log_new_class_confusion(fine_labels, y_matched, new_mask, space, N_CHILDREN)

            space_failures = []
            if acc_seed <= 0.99:
                space_failures.append(f"seed_pinning_broken={acc_seed:.4f}")
            if acc_probe <= 0.85:
                space_failures.append(f"probe_too_low={acc_probe:.4f}")
            if acc_new <= 0.85:
                space_failures.append(f"new_too_low={acc_new:.4f}")

            if space_failures:
                failed_spaces.append((space.value, space_failures))

        except Exception as e:
            logger.error(f"  [{space.value}] raised: {e!r}")
            failed_spaces.append((space.value, [repr(e)]))

    assert not failed_spaces, f"semi-sup hierarchical discovery failed for: {failed_spaces}"
    logger.info("  semi-sup hierarchical discovery correct across all spaces — OK")

# ==========================================================================
# Test 11 -- seeding determinism
# ==========================================================================

def test_11_seeding_determinism():
    logger.info("=" * 60)
    logger.info("TEST 11 — same seed reproduces identical labels/centroids")
    logger.info("=" * 60)

    N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER = 3, 3, 30, 8
    K_HIER = N_PARENTS * N_CHILDREN

    feats, fine_labels, _ = _make_hierarchical_blobs(
        N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER, space=Space.HYPERBOLIC, c=0.05,
    )
    l_idx = np.arange(0, len(feats), 5)
    u_idx = np.setdiff1d(np.arange(len(feats)), l_idx)
    l_feats = torch.tensor(feats[l_idx])
    l_targets = torch.tensor(fine_labels[l_idx])
    u_feats = torch.tensor(feats[u_idx])

    results = []
    for _ in range(2):
        km = GeometricSemiSupKMeans(k=K_HIER, space=Space.HYPERBOLIC, curvature=0.05,
                                     max_iterations=100, device=DEVICE, n_init=5)
        km.fit_mix(u_feats=u_feats, l_feats=l_feats, l_targets=l_targets, seed=123)
        results.append((km.labels_.clone(), km.cluster_centers_.clone(), km.inertia_))

    assert torch.equal(results[0][0], results[1][0]), "same seed -> different labels_ (determinism broken)"
    assert torch.allclose(results[0][1], results[1][1], atol=1e-5), "same seed -> different centroids"
    assert abs(results[0][2] - results[1][2]) < 1e-5, "same seed -> different inertia"
    logger.info("  identical seed -> identical labels/centroids/inertia across 2 calls — OK")

    # Informational only: on this easy, well-separated data with n_init=5
    # restarts, it's entirely possible (and NOT a bug) for two different
    # seeds to both converge to the one true global optimum and thus report
    # an identical result. This only becomes a meaningful discriminator on
    # harder, more ambiguous data with multiple distinct local optima.
    km_other = GeometricSemiSupKMeans(k=K_HIER, space=Space.HYPERBOLIC, curvature=0.05,
                                       max_iterations=100, device=DEVICE, n_init=5)
    km_other.fit_mix(u_feats=u_feats, l_feats=l_feats, l_targets=l_targets, seed=999)
    logger.info(
        f"  different seed gives different result: "
        f"{not torch.equal(km_other.labels_, results[0][0])} "
        f"(informational only -- False is expected/OK on easy, well-separated data)"
    )


# ==========================================================================
# Test 12 -- multi-restart should never do worse than a single restart
# ==========================================================================

def test_12_multirestart_beats_single():
    logger.info("=" * 60)
    logger.info("TEST 12 — n_init=5 inertia <= n_init=1 inertia, averaged over trials")
    logger.info("=" * 60)

    n_wins_or_ties = 0
    N_TRIALS = 10
    for trial in range(N_TRIALS):
        feats, fine_labels, _ = _make_hierarchical_blobs(
            3, 3, 20, 6, parent_sep=3.0, child_sep=1.2, child_jitter=0.5,
            space=Space.EUCLIDEAN, seed=trial,
        )
        km1 = GeometricSemiSupKMeans(k=9, space=Space.EUCLIDEAN, max_iterations=100, device=DEVICE, n_init=1)
        km1.fit_mix(torch.tensor(feats), torch.tensor(feats[:1]), torch.tensor(fine_labels[:1]), seed=trial)

        km5 = GeometricSemiSupKMeans(k=9, space=Space.EUCLIDEAN, max_iterations=100, device=DEVICE, n_init=5)
        km5.fit_mix(torch.tensor(feats), torch.tensor(feats[:1]), torch.tensor(fine_labels[:1]), seed=trial)

        if km5.inertia_ <= km1.inertia_ + 1e-6:
            n_wins_or_ties += 1

    logger.info(f"  n_init=5 matched-or-beat n_init=1 in {n_wins_or_ties}/{N_TRIALS} trials")
    assert n_wins_or_ties >= N_TRIALS - 1, (
        "multi-restart should essentially always match-or-beat a single restart "
        "(it's a strict superset of candidates) -- failure implies a bug in the "
        "best-of-n_init inertia comparison"
    )


# ==========================================================================
# Test 13 -- regression guard for the CUDA-generator device bug
# ==========================================================================

def test_13_hyperbolic_generator_device_regression():
    logger.info("=" * 60)
    logger.info("TEST 13 — hyperbolic generator device correctness (CUDA regression guard)")
    logger.info("=" * 60)

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for test_device in devices:
        feats, fine_labels, _ = _make_hierarchical_blobs(3, 2, 15, 6, space=Space.HYPERBOLIC, c=0.05)
        l_feats = torch.tensor(feats[:3])
        l_targets = torch.tensor(fine_labels[:3])
        u_feats = torch.tensor(feats[3:])

        km = GeometricSemiSupKMeans(k=6, space=Space.HYPERBOLIC, curvature=0.05,
                                     max_iterations=20, device=test_device, n_init=2)
        km.fit_mix(u_feats=u_feats, l_feats=l_feats, l_targets=l_targets, seed=0)
        assert torch.isfinite(km.cluster_centers_).all(), f"[{test_device}] non-finite centers"
        logger.info(f"  [{test_device}] seeded hyperbolic fit_mix completed without device errors — OK")


# ==========================================================================
# Test 14 -- pinned old-class centroid drift (seed-only vs converged)
# ==========================================================================

def test_14_pinned_centroid_drift():
    logger.info("=" * 60)
    logger.info("TEST 14 — pinned old-class centroid drift (seed-only vs converged)")
    logger.info("=" * 60)

    N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER = 3, 3, 30, 8
    K_HIER = N_PARENTS * N_CHILDREN

    for space in [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]:
        feats, fine_labels, parent_labels = _make_hierarchical_blobs(
            N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER,
            parent_sep=8.0, child_sep=1.5, child_jitter=0.25, space=space, c=0.05,
        )
        old_mask = parent_labels == 0
        rng = np.random.default_rng(0)
        seed_mask = np.zeros(len(feats), dtype=bool)
        for cls in np.unique(fine_labels[old_mask]):
            cls_idx = np.where((fine_labels == cls) & old_mask)[0]
            n_seed = max(1, len(cls_idx) // 2)
            seed_mask[rng.choice(cls_idx, size=n_seed, replace=False)] = True
        probe_mask = old_mask & ~seed_mask
        new_mask = ~old_mask

        l_feats = torch.tensor(feats[seed_mask])
        l_targets = torch.tensor(fine_labels[seed_mask])
        u_feats = torch.tensor(feats[probe_mask | new_mask])

        semi_km = GeometricSemiSupKMeans(k=K_HIER, space=space, curvature=0.05,
                                          max_iterations=100, device=DEVICE, n_init=5)
        semi_km.fit_mix(u_feats=u_feats, l_feats=l_feats, l_targets=l_targets, seed=0)
        final_centroids = semi_km.cluster_centers_.cpu().numpy()

        for cls in np.unique(fine_labels[old_mask]):
            seed_subset = feats[seed_mask & (fine_labels == cls)]
            seed_ref = _geometry_seed_reference(space, seed_subset, curvature=0.05, device=DEVICE)
            drift = _geometry_distance(space, final_centroids[cls], seed_ref, curvature=0.05, device=DEVICE)
            logger.info(f"  [{space.value}] class {cls}: seed-vs-final centroid drift = {drift:.4f}")


# ==========================================================================
# Test 15 -- frechet_clip_norm sweep: does it reduce hyperbolic drift?
# ==========================================================================

def test_15_frechet_clip_reduces_drift():
    logger.info("=" * 60)
    logger.info("TEST 15 — frechet_clip_norm sweep: does it reduce hyperbolic drift?")
    logger.info("=" * 60)

    N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER = 3, 3, 30, 8
    K_HIER = N_PARENTS * N_CHILDREN

    feats, fine_labels, parent_labels = _make_hierarchical_blobs(
        N_PARENTS, N_CHILDREN, N_PER_CHILD, D_HIER,
        parent_sep=8.0, child_sep=1.5, child_jitter=0.25, space=Space.HYPERBOLIC, c=0.05,
    )
    old_mask = parent_labels == 0
    rng = np.random.default_rng(0)
    seed_mask = np.zeros(len(feats), dtype=bool)
    for cls in np.unique(fine_labels[old_mask]):
        cls_idx = np.where((fine_labels == cls) & old_mask)[0]
        n_seed = max(1, len(cls_idx) // 2)
        seed_mask[rng.choice(cls_idx, size=n_seed, replace=False)] = True
    probe_mask = old_mask & ~seed_mask
    new_mask = ~old_mask

    l_feats = torch.tensor(feats[seed_mask])
    l_targets = torch.tensor(fine_labels[seed_mask])
    u_feats = torch.tensor(feats[probe_mask | new_mask])

    for clip in [None, 2.0, 1.0, 0.5, 0.25]:
        semi_km = GeometricSemiSupKMeans(
            k=K_HIER, space=Space.HYPERBOLIC, curvature=0.05, max_iterations=100,
            device=DEVICE, n_init=5, frechet_clip_norm=clip,
        )
        semi_km.fit_mix(u_feats=u_feats, l_feats=l_feats, l_targets=l_targets, seed=0)
        final_centroids = semi_km.cluster_centers_.cpu().numpy()

        drifts = []
        for cls in np.unique(fine_labels[old_mask]):
            seed_subset = feats[seed_mask & (fine_labels == cls)]
            seed_ref = _geometry_seed_reference(Space.HYPERBOLIC, seed_subset, curvature=0.05, device=DEVICE)
            drifts.append(_geometry_distance(Space.HYPERBOLIC, final_centroids[cls], seed_ref,
                                              curvature=0.05, device=DEVICE))

        y_pred = np.zeros(len(feats), dtype=np.int64)
        y_pred[seed_mask] = semi_km.labels_[:len(l_feats)].cpu().numpy()
        y_pred[probe_mask | new_mask] = semi_km.labels_[len(l_feats):].cpu().numpy()
        mapping = _hungarian_map(fine_labels, y_pred)
        y_matched = np.array([mapping.get(p, p) for p in y_pred])
        acc_probe = float(np.mean(y_matched[probe_mask] == fine_labels[probe_mask]))
        acc_new = float(np.mean(y_matched[new_mask] == fine_labels[new_mask]))

        logger.info(
            f"  clip={clip!s:>6} | mean_drift={np.mean(drifts):.4f} | "
            f"probe={acc_probe:.4f} | new={acc_new:.4f}"
        )


# ==========================================================================
# Runner
# ==========================================================================

if __name__ == "__main__":
    tests = [
        test_1_fit_mix_shapes,
        test_2_label_ordering,
        test_3_recovers_separated_blobs,
        test_4_reference_kwargs_swallowed,
        test_5_degenerate_tiny_labeled_set,
        test_6_space_specific_centroid_geometry,
        test_7_curvature_plumbing,
        test_8_known_centers_recovery,
        test_9_unsupervised_hierarchical_recovery,
        test_9b_unsupervised_hierarchical_recovery_multiseed,
        test_10_semisup_hierarchical_seed_probe_new,
        test_11_seeding_determinism,
        test_12_multirestart_beats_single,
        test_13_hyperbolic_generator_device_regression,
        test_14_pinned_centroid_drift,
        test_15_frechet_clip_reduces_drift,
    ]

    failures = []
    for t in tests:
        try:
            t()
        except AssertionError as e:
            logger.error(f"FAILED: {t.__name__} -> {e}")
            failures.append(t.__name__)
        except Exception as e:
            logger.error(f"ERROR (not an assertion): {t.__name__} -> {e!r}")
            failures.append(t.__name__)

    logger.info("=" * 60)
    if failures:
        logger.error(f"{len(failures)}/{len(tests)} kmeans diagnostic tests FAILED: {failures}")
        sys.exit(1)
    else:
        logger.info(f"ALL {len(tests)} kmeans diagnostic tests PASSED")
    logger.info("=" * 60)