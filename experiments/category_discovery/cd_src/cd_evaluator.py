from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np

from typing import Dict, Any
from torch.utils.data import DataLoader

from scipy.optimize import linear_sum_assignment
from loguru import logger

from src.utils.enums import Space
from experiments.category_discovery.cd_src.kmeans import GeometricKMeans



class CategoryDiscoveryEvaluator:
    def __init__(
        self,
        device: torch.device,
        num_known_classes: int,
        num_total_classes: int,
        space: Space,
        curvature: float = None,

    ):
        self.device = device
        self.num_known_classes = num_known_classes
        self.num_total_classes = num_total_classes
        self.space = space
        self.curvature = curvature

    @torch.no_grad()
    def run(self, model: nn.Module, loader: DataLoader) -> Dict[str, Any]:
        model.eval()
        all_embs, all_targets = [], []

        for batch in loader:
            # Unpack batch
            if isinstance(batch, (list, tuple)):
                x, targets = batch[0], batch[1]
            else:
                x = batch["img"]
                targets = batch["label"]

            if isinstance(x, list):
                x = x[0] # only use the first view
            
            x = x.to(self.device)
            targets = targets.to(self.device)
            
            out = model(x)
            # HypCD authors use the feature backbone output (Euclidean) for KMeans
            # use geometric aware embeddings
            emb = out["embeddings"] 
            
            all_embs.append(emb.cpu())
            all_targets.append(targets.cpu())

        all_embs = torch.cat(all_embs).numpy()
        all_targets = torch.cat(all_targets).numpy()

        cluster_metrics = self._evaluate_clustering(all_embs, all_targets)
        
        return cluster_metrics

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
        old_mask = targets < self.num_known_classes
        new_mask = targets >= self.num_known_classes

        # Calculate Accuracy
        acc_all = self._cluster_acc(targets, y_pred)

        acc_old = self._cluster_acc(targets[old_mask], y_pred[old_mask])
        acc_new = self._cluster_acc(targets[new_mask], y_pred[new_mask])

        results = {
            "eval/cluster_acc_all": acc_all,
            "eval/cluster_acc_old": acc_old,
            "eval/cluster_acc_new": acc_new,
        }
        
        logger.info(f"Results: All: {acc_all:.4f} | Old: {acc_old:.4f} | New: {acc_new:.4f}")
        return results