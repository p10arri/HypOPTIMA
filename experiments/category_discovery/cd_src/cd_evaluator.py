from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np

from typing import Dict, Any, Tuple
from torch.utils.data import DataLoader

from scipy.optimize import linear_sum_assignment
from loguru import logger
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, balanced_accuracy_score

from src.utils.enums import Space
from experiments.category_discovery.cd_src.kmeans import GeometricKMeans

class CategoryDiscoveryEvaluator:
    def __init__(
        self,
        device: torch.device,
        num_known_classes: int,
        num_total_classes: int,
        space: Space,
        curvature: float = 1.0,
    ):
        self.device = device
        self.num_known_classes = num_known_classes
        self.num_total_classes = num_total_classes
        self.space = space
        self.curvature = curvature

    @torch.no_grad()
    def run(self, model: nn.Module, loader: DataLoader) -> Dict[str, Any]:
        model.eval()
        all_embs, all_targets = self._collect_results(model, loader)
        cluster_metrics,_ = self._evaluate_clustering(all_embs, all_targets)
        return cluster_metrics

    @torch.no_grad()
    def evaluate_full_diagnostics(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, Any]:
        logger.info(f"Executing full diagnostic for Category Discovery on space:  {self.space.name}...")
        
        all_embs, all_targets = self._collect_results(model, dataloader)

        diagnostics, y_pred = self._evaluate_clustering(all_embs, all_targets)

        acc_all = diagnostics["eval/cluster_acc_all"]
        
        # Calculate split classification statistics using matched prediction spaces
        hungarian_matched_preds = self._get_hungarian_mapped_predictions(all_targets, y_pred)
        
        class_stats = self._compute_gcd_subset_metrics(all_targets, hungarian_matched_preds)

        diagnostics.update(
            {
            "mean_accuracy": acc_all,  # Maps back to standard CSV columns
            **class_stats,
            "raw": {
                "embeddings": all_embs,
                "labels": all_targets,
                "predictions": y_pred
                }
            }
        )
        logger.info(f"Diagnostics Complete -> All Acc: {acc_all:.4f} | Old Acc: {diagnostics['eval/cluster_acc_old']:.4f} | New Acc: {diagnostics['eval/cluster_acc_new']:.4f}")
        return diagnostics

    def _collect_results(self, model: nn.Module, loader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor]:
        model.eval()
        all_embs, all_targets = [], []

        for batch in loader:
            if isinstance(batch, (list, tuple)):
                x, targets = batch[0], batch[1]
            else:
                if "img" in batch and "label" in batch:
                    x = batch["img"]
                    targets = batch["label"]
                elif "unlabeled" in batch:
                    x = batch["unlabeled"]["img"]
                    targets = batch["unlabeled"]["label"]
                else:
                    x = batch["labeled"]["img"]
                    targets = batch["labeled"]["label"]

            if isinstance(x, list):
                x = x[0]
            
            x = x.to(self.device)
            out = model(x)

            # HypCD authors use the feature backbone output (Euclidean) for KMeans
            # use geometric aware embeddings
            all_embs.append(out["embeddings"].cpu())
            all_targets.append(targets.cpu())
        
        all_embs = torch.cat(all_embs).numpy()
        all_targets = torch.cat(all_targets).numpy()

        # debug
        unique_labels = np.unique(all_targets)
        logger.debug(f"[DEBUG]: Unique labels in evaluator: {unique_labels}")  
        

        return all_embs, all_targets

    def _cluster_acc(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_true.size == 0:
            return 0.0
        y_true = y_true.astype(np.int64)
        y_pred = y_pred.astype(np.int64)
        
        # Size of the cost matrix
        D = max(y_pred.max(), y_true.max()) + 1
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(y_pred.size):
            w[y_pred[i], y_true[i]] += 1

        # linear_sum_assignment finds the minimum cost. 
        row_ind, col_ind = linear_sum_assignment(w.max() - w) # maximize weights by (max - w).
        
        return sum([w[row_ind[i], col_ind[i]] for i in range(len(row_ind))]) / y_pred.size

    def _get_hungarian_mapped_predictions(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Map clusters to true labels using the Hungarian macthing."""
        D = max(y_pred.max(), y_true.max()) + 1
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(y_pred.size):
            w[y_pred[i], y_true[i]] += 1
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        
        mapping = {row: col for row, col in zip(row_ind, col_ind)}
        return np.array([mapping.get(p, p) for p in y_pred])

    def _compute_gcd_subset_metrics(self, y_true: np.ndarray, y_matched: np.ndarray) -> Dict[str, float]:
        """Compute F1-Scores and Balanced Accuracies split across subgroups."""

        old_mask = y_true < self.num_known_classes # Old mask targets: 0, 1, 2, 3, 4, 5, 6, 7, 8
        new_mask = y_true >= self.num_known_classes # New mask targets: 9, 10, 11, 12

        metrics = {}
        # Helper to compute macro metrics safely
        def get_sub_metrics(suffix: str, mask: np.ndarray):
            t_sub = y_true[mask]
            p_sub = y_matched[mask]
            if t_sub.size == 0:
                return {}
            return {
                f"f1_macro_{suffix}": float(f1_score(t_sub, p_sub, average="macro", zero_division=0)),
                f"balanced_accuracy_{suffix}": float(balanced_accuracy_score(t_sub, p_sub)),
            }

        metrics.update(get_sub_metrics("all", np.ones_like(old_mask)))
        metrics.update(get_sub_metrics("old", old_mask))
        metrics.update(get_sub_metrics("new", new_mask))
        
        metrics["mean_f1_macro"] = metrics.get("f1_macro_all", 0.0)
        metrics["mean_f1_weighted"] = float(f1_score(y_true, y_matched, average="weighted", zero_division=0))
        
        return metrics

    def _evaluate_clustering(self, embs: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
        """
        Evaluates KMeans clustering segmented by 'Old' (seen) vs 'New' (unseen) classes.
        """
        logger.info(f"Running KMeans (K={self.num_total_classes})...")
        
        kmeans = GeometricKMeans(
            space=self.space,
            n_clusters=self.num_total_classes,
            curvature=self.curvature,
            max_iter=100,
        )

        kmeans.fit(embs)
        y_pred = kmeans.labels_

        # Create masks for performance segmentation
        old_mask = targets < self.num_known_classes # Old mask targets: 0, 1, 2, 3, 4, 5, 6, 7, 8
        new_mask = targets >= self.num_known_classes # New mask targets: 9, 10, 11, 12

        # Accuracy
        acc_all = self._cluster_acc(targets, y_pred)
        acc_old = self._cluster_acc(targets[old_mask], y_pred[old_mask]) if np.any(old_mask) else 0.0
        acc_new = self._cluster_acc(targets[new_mask], y_pred[new_mask]) if np.any(new_mask) else 0.0

        results = {
            "eval/cluster_acc_all": acc_all,
            "eval/cluster_acc_old": acc_old,
            "eval/cluster_acc_new": acc_new,
        }
        
        logger.info(f"Results: All: {acc_all:.4f} | Old: {acc_old:.4f} | New: {acc_new:.4f}")
        return results, y_pred