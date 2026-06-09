from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np

from typing import Dict, Any, Tuple, List
from torch.utils.data import DataLoader

from scipy.optimize import linear_sum_assignment
from loguru import logger
from sklearn.metrics import f1_score, balanced_accuracy_score

from src.utils.enums import Space, UnifiedLabelMap
from experiments.category_discovery_v1.src.kmeans import GeometricSemiSupKMeans


class CategoryDiscoveryEvaluator:
    def __init__(
        self,
        device: torch.device,
        num_known_classes: int,
        num_total_classes: int,
        space: Space,
        curvature: float = 0.1,
        cluster_on_features: bool = False,
    ):
        self.device = device
        self.num_known_classes = num_known_classes
        self.num_total_classes = num_total_classes
        self.space = space
        self.curvature = curvature
        self.cluster_on_features = cluster_on_features # If True: run EUCLIDEAN semi-sup KMeans on backbone features
        self.semantic_map = UnifiedLabelMap.get_label_mapping()

    @torch.no_grad()
    def run(self, model: nn.Module, loader: DataLoader) -> Dict[str, Any]:
        model.eval()
        all_features, all_embs, all_logits, all_targets, all_sources = self._collect_results(model, loader)

        if self.cluster_on_features:
            cluster_feats = all_features
            cluster_space = Space.EUCLIDEAN
            logger.info("[Evaluator] clustering on EUCLIDEAN backbone features (all_features)")
        else:
            cluster_feats = all_embs
            cluster_space = self.space
            logger.info(f"[Evaluator] clustering on projector embeddings ({self.space.value})")

        emb_results = self._evaluate_cluster_metrics(
            features=cluster_feats,
            targets=all_targets,
            sources=all_sources,
            cluster_space=cluster_space,
        )

        results = {}
        results.update({f"emb/{k}": v for k, v in emb_results["metrics"].items()})

        results["raw"] = {
            "features":             all_features.cpu().numpy(),
            "embeddings":           all_embs.cpu().numpy(),
            "logits":               all_logits.cpu().numpy() if all_logits is not None else None,
            "labels":               all_targets.cpu().numpy(),
            "sources":              all_sources,
            "centroids":            None,
            "emb_predictions":      emb_results["y_pred"],
            "emb_centroid_labels":  emb_results["centroid_labels"],
            "emb_centroids":        emb_results["centroids"],
        }
        return results
    @torch.no_grad()
    def evaluate_full_diagnostics(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, Any]:
        return self.run(model, dataloader)

    def _collect_results(self, model, loader) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
        model.eval()
        all_features, all_embs, all_logits, all_targets, all_sources = [], [], [], [], []

        for batch in loader:
            if "img" in batch and "label" in batch:
                x = batch["img"]
                targets = batch["label"]
                sources = batch.get("source_split", ["unknown"] * len(targets))
                
            elif "unlabeled" in batch:
                x = batch["unlabeled"]["img"]
                targets = batch["unlabeled"]["label"]
                sources = batch["unlabeled"].get("source_split", ["unlabeled"] * len(targets))
            else:
                x = batch["labeled"]["img"]
                targets = batch["labeled"]["label"]
                sources = batch["labeled"].get("source_split", ["labeled"] * len(targets))
            
            x = x.to(self.device)
            out = model(x)


            all_features.append(out["features"].cpu())
            all_embs.append(out["embeddings"].cpu())
            if "logits" in out:
                all_logits.append(out["logits"].cpu())
            all_targets.append(targets.cpu())
            all_sources.extend(sources)

        # Keep these as PyTorch Tensors to safely execute mask slicing on device
        all_features = torch.cat(all_features)
        all_embs = torch.cat(all_embs)
        all_logits = torch.cat(all_logits) if all_logits else None
        all_targets = torch.cat(all_targets)

        unique_labels = np.unique(all_targets.numpy())
        logger.debug(f"[Evaluator] unique labels: {unique_labels} | "
                     f"logits: {None if all_logits is None else tuple(all_logits.shape)} | "
                     f"embeddings shape: {all_embs.shape}")

        return all_features, all_embs, all_logits, all_targets, all_sources

    def _get_global_hungarian_mapping(
            self, y_true: np.ndarray, y_pred: np.ndarray
        ) -> Dict[int, int]:
        D = self.num_total_classes
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(y_pred.size):
            pred_idx = min(y_pred[i], D - 1)
            true_idx = min(y_true[i], D - 1)
            w[pred_idx, true_idx] += 1
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        return {row: col for row, col in zip(row_ind, col_ind)}
    
    def _evaluate_cluster_metrics(
        self,
        features: torch.Tensor,
        targets:  torch.Tensor,
        sources:  List[str],
        cluster_space: Space,
    ) -> Dict[str, Any]:

        targets_np = targets.numpy()
        if self.num_total_classes == UnifiedLabelMap.num_classes():
            semantic_targets = np.array([self.semantic_map.get(t, t) for t in targets_np])
        else:
            semantic_targets = targets_np

        sources_np = np.array([str(s).lower() for s in sources])
        old_mask   = sources_np == "labeled"
        new_mask   = sources_np == "unlabeled"

        # Curvature is meaningless for Euclidean — GeometricKMeans drops it anyway,
        # but pass a clean value so logs aren't misleading.
        curvature = None if cluster_space == Space.EUCLIDEAN else self.curvature

        logger.info(
            f"Running geometric KMeans "
            f"(K={self.num_total_classes}, space={cluster_space.value})..."
        )

        l_feats   = features[old_mask].to(self.device)
        l_targets = torch.from_numpy(semantic_targets[old_mask]).to(self.device)
        u_feats   = features[new_mask].to(self.device)

        semi_km = GeometricSemiSupKMeans(
            k=self.num_total_classes,
            space=cluster_space,
            curvature=curvature if curvature is not None else 0.0,
            max_iterations=100,
            device=str(self.device),
        )
        semi_km.fit_mix(u_feats=u_feats, l_feats=l_feats, l_targets=l_targets)

        labels_from_km = semi_km.labels_.cpu().numpy()
        y_pred = np.zeros(len(features), dtype=np.int64)
        y_pred[old_mask] = labels_from_km[:len(l_feats)]
        y_pred[new_mask] = labels_from_km[len(l_feats):]

        centroids = semi_km.cluster_centers_.cpu().numpy()

        global_mapping  = self._get_global_hungarian_mapping(semantic_targets, y_pred)
        y_matched       = np.array([global_mapping.get(p, p) for p in y_pred])
        centroid_labels = np.array([
            global_mapping.get(c, c) for c in range(self.num_total_classes)
        ])

        acc_all = float(np.mean(y_matched == semantic_targets))
        acc_old = float(np.mean(y_matched[old_mask] == semantic_targets[old_mask])) if np.any(old_mask) else 0.0
        acc_new = float(np.mean(y_matched[new_mask] == semantic_targets[new_mask])) if np.any(new_mask) else 0.0

        metrics = {
            "eval/cluster_acc_all": acc_all,
            "eval/cluster_acc_old": acc_old,
            "eval/cluster_acc_new": acc_new,
            "mean_accuracy":         acc_all,
            "f1_macro_all":  float(f1_score(semantic_targets, y_matched, average="macro", zero_division=0)),
            "f1_macro_old":  float(f1_score(semantic_targets[old_mask], y_matched[old_mask], average="macro", zero_division=0)) if np.any(old_mask) else 0.0,
            "f1_macro_new":  float(f1_score(semantic_targets[new_mask], y_matched[new_mask], average="macro", zero_division=0)) if np.any(new_mask) else 0.0,
            "balanced_accuracy_all": float(balanced_accuracy_score(semantic_targets, y_matched)),
            "balanced_accuracy_old": float(balanced_accuracy_score(semantic_targets[old_mask], y_matched[old_mask])) if np.any(old_mask) else 0.0,
            "balanced_accuracy_new": float(balanced_accuracy_score(semantic_targets[new_mask], y_matched[new_mask])) if np.any(new_mask) else 0.0,
        }

        logger.info(f"All: {acc_all:.4f} | Old: {acc_old:.4f} | New: {acc_new:.4f}")

        return {
            "metrics":         metrics,
            "y_pred":          y_pred,
            "y_matched":       y_matched,
            "centroid_labels": centroid_labels,
            "centroids":       centroids,
        }