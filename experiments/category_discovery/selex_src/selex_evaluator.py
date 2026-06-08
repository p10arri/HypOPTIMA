from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.optimize import linear_sum_assignment
from loguru import logger

from src.utils.enums import Space, UnifiedLabelMap
from experiments.category_discovery.cd_src.kmeans import GeometricKMeans


def _cluster_acc(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Dict[int, int], np.ndarray]:
    """
    Hungarian-matched clustering accuracy mapping. Returns (mapping, matched_pred).
    Mirrors the v2 metric: build a confusion matrix over the union label range,
    optimally assign clusters to ground-truth classes, remap predictions.
    """
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    D = int(max(y_pred.max(), y_true.max())) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    mapping = {int(r): int(c) for r, c in zip(row_ind, col_ind)}
    y_matched = np.array([mapping.get(int(p), int(p)) for p in y_pred])
    return mapping, y_matched


def split_cluster_acc_v2(
    y_true: np.ndarray, y_pred: np.ndarray, mask_old: np.ndarray
) -> Tuple[float, float, float]:
    """
    All / Old / New accuracy under a SINGLE global Hungarian matching computed
    over the full set, exactly as the HypCD/GCD 'v2' evaluator does:
      - match once on everything
      - All  = accuracy over all samples
      - Old  = accuracy over samples whose TRUE label is a seen class
      - New  = accuracy over samples whose TRUE label is a novel class
    `mask_old` is a boolean array (True = sample's true class is an Old class).
    """
    _, y_matched = _cluster_acc(y_true, y_pred)
    correct = (y_matched == y_true)

    all_acc = float(correct.mean())
    old_acc = float(correct[mask_old].mean()) if np.any(mask_old) else 0.0
    new_mask = ~mask_old
    new_acc = float(correct[new_mask].mean()) if np.any(new_mask) else 0.0
    return all_acc, old_acc, new_acc


class HypSelExEvaluator:
    """
    Faithful HypSelEx-style evaluation for this repo's GeometricModel.

    Parameters
    ----------
    semisup_kmeans_cls : the injected semi-supervised KMeans class with the
        reference API: K_Means(k=..., tolerance=..., max_iterations=...,
        init='k-means++', n_init=1, ..., cluster_size=...).fit_mix(u, l, lt)
        exposing .labels_ and .cluster_centers_.  Pass HypCD's
        methods.clustering.faster_mix_k_means_pytorch.K_Means.
    num_labeled_classes / num_unlabeled_classes : the K split for KMeans.
    space, curvature : used only for the plain-KMeans (GeometricKMeans) path.
    unbalanced : if True, no cluster_size constraint (reference --unbalanced).
    """

    def __init__(
        self,
        device: torch.device,
        semisup_kmeans_cls: Callable,
        num_labeled_classes: int,
        num_unlabeled_classes: int,
        space: Space,
        curvature: float = 0.05,
        unbalanced: bool = False,
    ):
        self.device = device
        self.KMeans = semisup_kmeans_cls
        self.n_labeled = int(num_labeled_classes)
        self.n_unlabeled = int(num_unlabeled_classes)
        self.K = self.n_labeled + self.n_unlabeled
        self.space = space
        self.curvature = curvature
        self.unbalanced = unbalanced
        self.semantic_map = UnifiedLabelMap.get_label_mapping()
        self.known_ids = set(int(i) for i in UnifiedLabelMap.get_known_labels())

    # ── feature collection (BACKBONE, normalized — reference behaviour) ─────
    @torch.no_grad()
    def _collect(
        self, model: nn.Module, loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        model.eval()
        feats, targets, sources = [], [], []

        for batch in loader:
            x, y, src = self._unpack(batch)
            x = x.to(self.device)
            out = model(x)
            f = out["features"] if isinstance(out, dict) else out
            feats.append(F.normalize(f, dim=-1).cpu().numpy())
            targets.append(y.cpu().numpy())
            sources.extend(src)

        feats = np.concatenate(feats)
        targets = np.concatenate(targets).astype(np.int64)
        sources = np.array([str(s).lower() for s in sources])
        return feats, targets, sources

    # ── semantic mapping + Old/New mask, matching this repo's evaluator ─────
    def _semantic(self, targets: np.ndarray) -> np.ndarray:
        if self.K == UnifiedLabelMap.num_classes():
            return np.array([self.semantic_map.get(t, t) for t in targets], dtype=np.int64)
        return targets

    def _old_mask(self, semantic_targets: np.ndarray, sources: np.ndarray) -> np.ndarray:
        """
        Old = sample is from a SEEN class. Prefer the explicit source tag
        ('labeled'); fall back to membership in the known-class id set.
        """
        if np.any(sources == "labeled") or np.any(sources == "unlabeled"):
            return sources == "labeled"
        return np.array([int(t) in self.known_ids for t in semantic_targets], dtype=bool)

    # ── (A) semi-supervised KMeans (reference test()) ───────────────────────
    @torch.no_grad()
    def evaluate_semisup(
        self, model: nn.Module, loader: DataLoader
    ) -> Dict[str, Any]:
        feats, targets, sources = self._collect(model, loader)
        semantic = self._semantic(targets)
        old_mask = self._old_mask(semantic, sources)
        n_samples = len(semantic)

        l_feats = feats[old_mask]
        u_feats = feats[~old_mask]
        l_targets = semantic[old_mask]

        cluster_size = None if self.unbalanced else math.ceil(n_samples / self.K)
        km = self.KMeans(
            k=self.K, tolerance=1e-4, max_iterations=10, init="k-means++",
            n_init=1, random_state=None, n_jobs=None, pairwise_batch_size=1024,
            mode=None, protos=None, cluster_size=cluster_size,
        )
        lf, uf, lt = (
            torch.from_numpy(x).to(self.device)
            for x in (l_feats, u_feats, l_targets)
        )
        km.fit_mix(uf, lf, lt)
        all_preds = km.labels_.cpu().numpy()

        reorder = np.concatenate([np.where(old_mask)[0], np.where(~old_mask)[0]])
        semantic_ord = semantic[reorder]
        old_mask_ord = old_mask[reorder]
        ss_all, ss_old, ss_new = split_cluster_acc_v2(semantic_ord, all_preds, old_mask_ord)

        logger.info(
            f"[SelEx | ss-kmeans] All {ss_all:.4f} | Old {ss_old:.4f} | New {ss_new:.4f}"
        )
        return {
            "selex/ss_all": ss_all,
            "selex/ss_old": ss_old,
            "selex/ss_new": ss_new,
            "raw/ss_preds": all_preds,
            "raw/targets": semantic,
            "raw/old_mask": old_mask,
        }

    # ── (B) plain unsupervised KMeans (reference test_kmeans) ───────────────
    @torch.no_grad()
    def evaluate_kmeans(
        self, model: nn.Module, loader: DataLoader
    ) -> Dict[str, Any]:
        feats, targets, sources = self._collect(model, loader)
        semantic = self._semantic(targets)
        old_mask = self._old_mask(semantic, sources)

        km = GeometricKMeans(
            space=self.space, n_clusters=self.K,
            curvature=self.curvature, max_iter=100, device=self.device,
        )
        km.fit(feats)
        preds = np.asarray(km.labels_)

        km_all, km_old, km_new = split_cluster_acc_v2(semantic, preds, old_mask)
        logger.info(
            f"[SelEx | kmeans   ] All {km_all:.4f} | Old {km_old:.4f} | New {km_new:.4f}"
        )
        return {
            "selex/km_all": km_all,
            "selex/km_old": km_old,
            "selex/km_new": km_new,
            "raw/km_preds": preds,
        }

    # ── full run: both strategies, reference-style combined report ──────────
    @torch.no_grad()
    def run(self, model: nn.Module, loader: DataLoader) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        results.update(self.evaluate_semisup(model, loader))
        results.update(self.evaluate_kmeans(model, loader))
        logger.info(
            "[SelEx] summary | "
            f"ss(All/Old/New)={results['selex/ss_all']:.4f}/"
            f"{results['selex/ss_old']:.4f}/{results['selex/ss_new']:.4f} | "
            f"km(All/Old/New)={results['selex/km_all']:.4f}/"
            f"{results['selex/km_old']:.4f}/{results['selex/km_new']:.4f}"
        )
        return results

    # ── batch unpacking: supports joint-test dicts and SelEx merged tuples ──
    @staticmethod
    def _unpack(batch) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        # SelEx merged tuple: (images, labels, uq_idxs, mask_lab)
        if isinstance(batch, (list, tuple)) and not isinstance(batch[0], dict):
            images, label, _uq, mask_lab = batch
            if isinstance(images, (list, tuple)):
                images = images[0]
            src = ["labeled" if bool(m) else "unlabeled" for m in mask_lab]
            return images, label, src
        # joint test dict (EvalDatasetWrapper): {"img","label","source_split",...}
        img = batch["img"]
        if isinstance(img, (list, tuple)):
            img = img[0]
        label = batch["label"]
        src = batch.get("source_split", ["unknown"] * len(label))
        if isinstance(src, str):
            src = [src] * len(label)
        return img, label, list(src)