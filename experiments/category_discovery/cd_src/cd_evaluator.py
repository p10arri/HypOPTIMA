from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from loguru import logger

class CategoryDiscoveryEvaluator:
    def __init__(
        self,
        device: torch.device,
        num_known_classes: int,
        num_total_classes: int,
    ):
        self.device = device
        self.num_known_classes = num_known_classes
        self.num_total_classes = num_total_classes

    @torch.no_grad()
    def run(self, model: nn.Module, loader: DataLoader) -> Dict[str, Any]:
        model.eval()
        all_embs, all_targets = [], []

        for batch in loader:

            x = batch["img"] if isinstance(batch, dict) else batch[0]
            y = batch["label"] if isinstance(batch, dict) else batch[1]
            
            x = x.to(self.device)
            
            # HypCD authors use the feature backbone output (Euclidean) for KMeans
            out = model(x)
            # take backbone features, not the hyperbolic projection
            emb = out["features"] 
            
            all_embs.append(emb.cpu())
            all_targets.append(y.cpu())

        all_embs = torch.cat(all_embs).numpy()
        all_targets = torch.cat(all_targets).numpy()

        # Perform Global Clustering
        cluster_metrics = self._evaluate_clustering(all_embs, all_targets)
        
        return cluster_metrics

    def _cluster_acc(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Hungarian Algorithm to find the best mapping between cluster IDs and labels.
        Matches the implementation style used in GCD papers.
        """
        if y_true.size == 0:
            return 0.0
            
        y_true = y_true.astype(np.int64)
        y_pred = y_pred.astype(np.int64)
        
        # Calculate the size of the cost matrix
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
        
        # In GCD, cluster ALL data together first
        kmeans = KMeans(n_clusters=self.num_total_classes, random_state=0, n_init=10)
        y_pred = kmeans.fit_predict(embs)

        # Create masks for performance segmentation
        old_mask = targets < self.num_known_classes
        new_mask = targets >= self.num_known_classes # Fixed to ensure no overlap

        # Calculate Accuracy
        # NOTE: ACC is calculated globally, but reported separately for subsets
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