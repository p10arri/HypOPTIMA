from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np

from typing import Dict, Any, Tuple
from torch.utils.data import DataLoader

from scipy.optimize import linear_sum_assignment
from loguru import logger
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, balanced_accuracy_score

from src.utils.enums import Space, UnionLabelMap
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
        self.semantic_map = UnionLabelMap.get_label_group_lookup()

    @torch.no_grad()
    def run(self, model: nn.Module, loader: DataLoader) -> Dict[str, Any]:
        model.eval()
        all_embs, all_targets = self._collect_results(model, loader)
        diagnostics = self._evaluate_all_metrics(all_embs, all_targets)

        return diagnostics

    @torch.no_grad()
    def evaluate_full_diagnostics(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, Any]:
        return self.run(model, dataloader)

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

    def _get_global_hungarian_mapping(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[int, int]:
        D = self.num_total_classes
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(y_pred.size):
            w[y_pred[i], y_true[i]] += 1
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        return {row: col for row, col in zip(row_ind, col_ind)}
    
    def _cluster_acc(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_true.size == 0:
            return 0.0
        y_true = y_true.astype(np.int64)
        y_pred = y_pred.astype(np.int64)
        
        # Cost matrix
        D = self.num_total_classes
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(y_pred.size):
            w[y_pred[i], y_true[i]] += 1

        # linear_sum_assignment finds the minimum cost. 
        row_ind, col_ind = linear_sum_assignment(w.max() - w) # maximize weights by (max - w).
        
        return sum([w[row_ind[i], col_ind[i]] for i in range(len(row_ind))]) / y_pred.size

    def evaluate_open_set_proximity(self, embs: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
        """
        Forces clustering into only the KNOWN categories (K=9).
        """       
        # Map ground truth labels to known 9 classes
        semantic_targets = np.array([self.semantic_map.get(t, t) for t in targets])
        
        # Force everything greater than or equal to known classes to a single "Unknown" index
        open_set_targets = np.where(semantic_targets >= self.num_known_classes, self.num_known_classes, semantic_targets)

        kmeans = GeometricKMeans(
            space=self.space,
            n_clusters=self.num_known_classes + 1,
            curvature=self.curvature,
            max_iter=100,
        )
        kmeans.fit(embs)
        y_pred = kmeans.labels_
        
        # Cost matrix for matching
        D = self.num_known_classes +1
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(y_pred.size):
            if y_pred[i] < D and semantic_targets[i] < D:
                w[y_pred[i], semantic_targets[i]] += 1
                
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        base_mapping = {row: col for row, col in zip(row_ind, col_ind)}
        y_matched = np.array([base_mapping.get(p, p) for p in y_pred])
        
        new_mask = open_set_targets == self.num_known_classes
        proximity_acc_new = np.mean(y_matched[new_mask] == open_set_targets[new_mask]) if np.any(new_mask) else 0.0
        proximity_acc_all = np.mean(y_matched == open_set_targets)
        
        return {
            "eval/open_set_proximity_acc_new": float(proximity_acc_new),
            "eval/open_set_proximity_acc_all": float(proximity_acc_all),
        }
    
    def _evaluate_all_metrics(self, embs: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
        logger.info(f"Running Geometric KMeans (K={self.num_total_classes})...")
        
        semantic_targets = targets
        # Map targets to union evaluation space (K=11) if expected number of classes 11
        if self.num_total_classes == UnionLabelMap.num_classes():
            semantic_targets = np.array([self.semantic_map.get(t, t) for t in targets])

        kmeans = GeometricKMeans(
            space=self.space,
            n_clusters=self.num_total_classes,
            curvature=self.curvature,
            max_iter=100,
        )
        kmeans.fit(embs)
        y_pred = kmeans.labels_

        # GLOBAL Hungarian Mapping
        global_mapping = self._get_global_hungarian_mapping(semantic_targets, y_pred)
        y_matched = np.array([global_mapping.get(p, p) for p in y_pred])

        # classification separation masks
        old_mask = semantic_targets < self.num_known_classes
        new_mask = semantic_targets >= self.num_known_classes

        # Global GCD Cluster Accuracy
        acc_all = np.mean(y_matched == semantic_targets)
        acc_old = np.mean(y_matched[old_mask] == semantic_targets[old_mask]) if np.any(old_mask) else 0.0
        acc_new = np.mean(y_matched[new_mask] == semantic_targets[new_mask]) if np.any(new_mask) else 0.0

        results = {
            "eval/cluster_acc_all": float(acc_all),
            "eval/cluster_acc_old": float(acc_old),
            "eval/cluster_acc_new": float(acc_new),
            "mean_accuracy": float(acc_all),
            "f1_macro_all": float(f1_score(semantic_targets, y_matched, average="macro", zero_division=0)),
            "f1_macro_old": float(f1_score(semantic_targets[old_mask], y_matched[old_mask], average="macro", zero_division=0)) if np.any(old_mask) else 0.0,
            "f1_macro_new": float(f1_score(semantic_targets[new_mask], y_matched[new_mask], average="macro", zero_division=0)) if np.any(new_mask) else 0.0,
            "balanced_accuracy_all": float(balanced_accuracy_score(semantic_targets, y_matched)),
            "balanced_accuracy_old": float(balanced_accuracy_score(semantic_targets[old_mask], y_matched[old_mask])) if np.any(old_mask) else 0.0,
            "balanced_accuracy_new": float(balanced_accuracy_score(semantic_targets[new_mask], y_matched[new_mask])) if np.any(new_mask) else 0.0,
        }

        logger.info(f"Results: All: {acc_all:.4f} | Old: {acc_old:.4f} | New: {acc_new:.4f}")
        
        proximity_results = self.evaluate_open_set_proximity(embs, targets)
        results.update(proximity_results)
        logger.info(f"Open-Set Proximity (New): {proximity_results['eval/open_set_proximity_acc_new']:.4f}")

        results["raw"] = {
            "embeddings": embs,
            "labels": targets,
            "predictions": y_pred
        }
        return results