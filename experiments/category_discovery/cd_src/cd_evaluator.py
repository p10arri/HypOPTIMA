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
from experiments.category_discovery.cd_src.kmeans import GeometricKMeans

class CategoryDiscoveryEvaluator:
    def __init__(
        self,
        device: torch.device,
        num_known_classes: int,
        num_total_classes: int,
        space: Space,
        curvature: float = 0.1,
    ):
        self.device = device
        self.num_known_classes = num_known_classes
        self.num_total_classes = num_total_classes
        self.space = space
        self.curvature = curvature
        self.semantic_map = UnifiedLabelMap.get_label_mapping()

    @torch.no_grad()
    def run(self, model: nn.Module, loader: DataLoader) -> Dict[str, Any]:
        model.eval()
        all_embs, all_logits, all_targets, all_sources = self._collect_results(model, loader)

        # embedding-space evaluation (geometry-aware KMeans)
        emb_results = self._evaluate_cluster_metrics(
            features=all_embs,
            targets=all_targets,
            sources=all_sources,
            use_geometric_kmeans=True,
            tag="emb",
        )

        # logit-space evaluation (argmax = nearest learned prototype)
        logit_results = self._evaluate_cluster_metrics(
            features=all_logits,
            targets=all_targets,
            sources=all_sources,
            use_geometric_kmeans=False,
            tag="logit",
        )

        # Primary score  from the logit (argmax) 
        results = {}
        results.update(logit_results["metrics"])
        results.update({
            f"emb/{k}": v
            for k, v in emb_results["metrics"].items()
        })

        results["raw"] = {
            "embeddings":           all_embs,
            "logits":               all_logits,
            "labels":               all_targets,
            "sources":              all_sources,
            # logit branch
            "predictions":          logit_results["y_pred"],
            "centroid_labels":      logit_results["centroid_labels"],
            "centroids":            None,   # no KMeans centroids; visualizer recomputes from embs
            # embedding branch
            "emb_predictions":      emb_results["y_pred"],
            "emb_centroid_labels":  emb_results["centroid_labels"],
            "emb_centroids":        emb_results["centroids"],
        }

        return results

    @torch.no_grad()
    def evaluate_full_diagnostics(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, Any]:
        return self.run(model, dataloader)

    def _collect_results(self, model, loader) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        model.eval()
        all_embs, all_logits, all_targets, all_sources = [], [], [], []

        for batch in loader:
            # Batch already stripped from "labeled" and "unlabeled" key
            if "img" in batch and "label" in batch:
                x = batch["img"]
                targets = batch["label"]
                sources = batch.get("source_split", ["unknown"] * len(targets))
                
            # Fallback: training unpacking mode
            elif "unlabeled" in batch:
                x = batch["unlabeled"]["img"]
                targets = batch["unlabeled"]["label"]
                sources = batch["unlabeled"].get("source_split", ["unlabeled"] * len(targets))
            else:
                x = batch["labeled"]["img"]
                targets = batch["labeled"]["label"]
                sources = batch["unlabeled"].get("source_split", ["unlabeled"] * len(targets))
            
            x = x.to(self.device)
            out = model(x)

            # HypCD authors use the feature backbone output (Euclidean) for KMeans
            # use geometric aware embeddings
            all_embs.append(out["embeddings"].cpu())
            all_logits.append(out["logits"].cpu())
            all_targets.append(targets.cpu())
            all_sources.extend(sources)

        all_embs = torch.cat(all_embs).numpy()
        all_logits = torch.cat(all_logits).numpy()
        all_targets = torch.cat(all_targets).numpy()

        unique_labels = np.unique(all_targets)
        logger.debug(f"[Evaluator] unique labels: {unique_labels} | "
                     f"logits shape: {all_logits.shape} | "
                     f"embeddings shape: {all_embs.shape}")

        return all_embs, all_logits, all_targets, all_sources

    def _get_global_hungarian_mapping(
            self, y_true: np.ndarray, y_pred: np.ndarray
        ) -> Dict[int, int]:

        D = self.num_total_classes
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(y_pred.size):
            # Avoid IndexError by clipping bounds on unseen cluster labels
            pred_idx = min(y_pred[i], D - 1)
            true_idx = min(y_true[i], D - 1)
            w[pred_idx, true_idx] += 1
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        return {row: col for row, col in zip(row_ind, col_ind)}
    
    def _evaluate_cluster_metrics(
        self,
        features: np.ndarray,
        targets:  np.ndarray,
        sources:  List[str],
        use_geometric_kmeans: bool,
        tag: str,
    ) -> Dict[str, Any]:
        """
        Runs assignment → Hungarian matching → metrics for one feature space.

        use_geometric_kmeans=True  : geometry-aware KMeans on embeddings
        use_geometric_kmeans=False : argmax of logits — nearest learned prototype
                                     assignment, equivalent to the
                                     HypSimGCD reference evaluation strategy
        """
        semantic_targets = targets
        if self.num_total_classes == UnifiedLabelMap.num_classes():
            semantic_targets = np.array([self.semantic_map.get(t, t) for t in targets])

        centroids = None

        if use_geometric_kmeans:
            logger.info(
                f"[{tag}] Running geometric KMeans "
                f"(K={self.num_total_classes}, space={self.space.value})..."
            )
            kmeans = GeometricKMeans(
                space=self.space,
                n_clusters=self.num_total_classes,
                curvature=self.curvature,
                max_iter=100,
                device=self.device,
            )
            kmeans.fit(features)
            y_pred = kmeans.labels_
            centroids = (
                kmeans.centroids.detach().cpu().numpy()
                if hasattr(kmeans.centroids, "detach")
                else kmeans.centroids
            )
        else:
            # argmax assignment: logit_c = -dist_hyp(z, prototype_c)
            # cluster centers trained by DistillLoss + SupCE.
            logger.info(f"[{tag}] Running argmax assignment (nearest learned prototype)...")
            y_pred = np.argmax(features, axis=1)

        global_mapping  = self._get_global_hungarian_mapping(semantic_targets, y_pred)
        y_matched       = np.array([global_mapping.get(p, p) for p in y_pred])
        centroid_labels = np.array([
            global_mapping.get(c, c) for c in range(self.num_total_classes)
        ])

        sources_np = np.array([str(s).lower() for s in sources])
        old_mask   = sources_np == "labeled"
        new_mask   = sources_np == "unlabeled"

        acc_all = float(np.mean(y_matched == semantic_targets))
        acc_old = float(np.mean(y_matched[old_mask] == semantic_targets[old_mask])) if np.any(old_mask) else 0.0
        acc_new = float(np.mean(y_matched[new_mask] == semantic_targets[new_mask])) if np.any(new_mask) else 0.0

        metrics = {
            "eval/cluster_acc_all": acc_all,
            "eval/cluster_acc_old": acc_old,
            "eval/cluster_acc_new": acc_new,
            "mean_accuracy":        acc_all,
            "f1_macro_all":  float(f1_score(semantic_targets, y_matched, average="macro", zero_division=0)),
            "f1_macro_old":  float(f1_score(semantic_targets[old_mask], y_matched[old_mask], average="macro", zero_division=0)) if np.any(old_mask) else 0.0,
            "f1_macro_new":  float(f1_score(semantic_targets[new_mask], y_matched[new_mask], average="macro", zero_division=0)) if np.any(new_mask) else 0.0,
            "balanced_accuracy_all": float(balanced_accuracy_score(semantic_targets, y_matched)),
            "balanced_accuracy_old": float(balanced_accuracy_score(semantic_targets[old_mask], y_matched[old_mask])) if np.any(old_mask) else 0.0,
            "balanced_accuracy_new": float(balanced_accuracy_score(semantic_targets[new_mask], y_matched[new_mask])) if np.any(new_mask) else 0.0,
        }

        logger.info(
            f"[{tag}] All: {acc_all:.4f} | Old: {acc_old:.4f} | New: {acc_new:.4f}"
        )

        return {
            "metrics":        metrics,
            "y_pred":         y_pred,
            "y_matched":      y_matched,
            "centroid_labels": centroid_labels,
            "centroids":      centroids,
        }

    #####
    # NOTE: Open set not neccesary the unknown classes account for the whole class space.
    # def evaluate_open_set_proximity(self, embs: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
    #     """
    #     Forces clustering into only the KNOWN categories (K=9).
    #     """       
    #     # Map ground truth labels to known 9 classes
    #     semantic_targets = np.array([self.semantic_map.get(t, t) for t in targets])
        
    #     # Force everything greater than or equal to known classes to a single "Unknown" index
    #     open_set_targets = np.where(semantic_targets >= self.num_known_classes, self.num_known_classes, semantic_targets)

    #     kmeans = GeometricKMeans(
    #         space=self.space,
    #         n_clusters=self.num_known_classes + 1,
    #         curvature=self.curvature,
    #         max_iter=100,
    #         device=self.device
    #     )
    #     kmeans.fit(embs)
    #     y_pred = kmeans.labels_
        
    #     # Cost matrix for matching
    #     D = self.num_known_classes +1
    #     w = np.zeros((D, D), dtype=np.int64)
    #     for i in range(y_pred.size):
    #         if y_pred[i] < D and semantic_targets[i] < D:
    #             w[y_pred[i], semantic_targets[i]] += 1
                
    #     row_ind, col_ind = linear_sum_assignment(w.max() - w)
    #     base_mapping = {row: col for row, col in zip(row_ind, col_ind)}
    #     y_matched = np.array([base_mapping.get(p, p) for p in y_pred])
        
    #     new_mask = open_set_targets == self.num_known_classes
    #     proximity_acc_new = np.mean(y_matched[new_mask] == open_set_targets[new_mask]) if np.any(new_mask) else 0.0
    #     proximity_acc_all = np.mean(y_matched == open_set_targets)
        
    #     return {
    #         "eval/open_set_proximity_acc_new": float(proximity_acc_new),
    #         "eval/open_set_proximity_acc_all": float(proximity_acc_all),
    #     }