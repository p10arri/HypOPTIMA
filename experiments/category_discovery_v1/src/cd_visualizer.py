import os

import torch
import numpy as np
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from scipy.optimize import linear_sum_assignment
from typing import Optional, Union
from src.utils.enums import Space, NineClassesLabel, KermanyLabel, UnifiedLabelMap
from src.visualizer import Visualizer
from loguru import logger



class CategoryDiscoveryVisualizer(Visualizer):
    def __init__(self, space: Space, num_known_classes: int = 9, **kwargs):
        super().__init__(space=space, **kwargs)
        self.num_known_classes = num_known_classes
        self.combined_class_names = UnifiedLabelMap.get_all_label_names()

        self.source_markers = {"Labeled": "o", "Unlabeled": "X"}

        unique_groups = [
            "AMD", "CNV", "DME", "iAMD", "DME_NEW", "HEALTHY", "HEALTHY_NEW",
            "RVO", "STARGARDT", "iAMD_NEW", "CNV_NEW"
        ]
        self.amd_group_labels = ["CNV1", "CNV2", "CNV3", "GA", "IAMD"]

        tab10_colors = sns.color_palette("tab10", len(unique_groups))
        self.custom_palette = {group: color for group, color in zip(unique_groups, tab10_colors)}
        
        self.cnv_subtype_ids = {
            NineClassesLabel.CNV1.value,
            NineClassesLabel.CNV2.value,
            NineClassesLabel.CNV3.value,
        }  # {0, 1, 2}
        self.cnv_canonical_id = UnifiedLabelMap.get_mapped_label(KermanyLabel.CNV.value)  # 9

    def _fold_kermany_cnv_into_subtypes(
            self, targets: np.ndarray, remapped_preds: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
        targets = targets.copy()
        kermany_cnv_row = targets == self.cnv_canonical_id
        matched_a_subtype = np.isin(remapped_preds, list(self.cnv_subtype_ids))

        fold_as_correct = kermany_cnv_row & matched_a_subtype
        targets[fold_as_correct] = remapped_preds[fold_as_correct]

        drop = kermany_cnv_row & ~matched_a_subtype
        if np.any(drop):
            logger.warning(
                f"[{self.experiment}] Dropping {int(drop.sum())} Kermany.CNV sample(s) from "
                f"the confusion-matrix plot: matched cluster wasn't a CNV subtype, and there's "
                f"no ground-truth subtype to score them against."
            )

        keep = ~drop
        return targets[keep], remapped_preds[keep]
    
    def _get_gcd_class_names(self, labels: np.ndarray) -> list:
        """Map indices to class-name strings via UnifiedLabelMap."""
        mapped_names = []
        for label in labels:
            name = UnifiedLabelMap.get_label_name(int(label))
            if name == "NORMAL_NEW":
                name = "HEALTHY_NEW"
            mapped_names.append(name)
        return mapped_names

    def map_labels_to_amd_grouped(self, labels_np: np.ndarray) -> np.ndarray:
        """Remaps labels so all individual AMD sub-classes share a single ID."""
        to_merge = self.amd_group_labels
        amd_group_id = None
        remapped_labels = labels_np.copy()

        for label_id in np.unique(labels_np):
            name = UnifiedLabelMap.get_label_name(int(label_id))
            if name == "NORMAL_NEW":
                name = "HEALTHY_NEW"
            if name.upper() in to_merge:
                if amd_group_id is None:
                    amd_group_id = int(label_id)
                remapped_labels[labels_np == label_id] = amd_group_id
        return remapped_labels

    def _process_source_split(self, labels: np.ndarray, sources: Optional[Union[np.ndarray, list]]) -> list:
        if sources is not None:
            return [str(s).capitalize() for s in sources]
        known_ids = UnifiedLabelMap.get_known_labels()
        source_split = []
        for label in labels:
            source_split.append("Labeled" if int(label) in known_ids else "Unlabeled")
        return source_split

    def _project_data_and_centroids_together(
            self,
            embs_high: np.ndarray,
            centroids_high: Optional[np.ndarray],
        ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """
        UMAP-project embeddings and (optionally) the KMeans centroids in a single
        fit so they share the same 2D manifold. No centroid recomputation.
        """
        if centroids_high is None:
            return self._prepare_2d_embeddings(embs_high), None

        n_samples = embs_high.shape[0]
        combined_high = np.vstack([embs_high, centroids_high])
        combined_2d = self._prepare_2d_embeddings(combined_high)
        return combined_2d[:n_samples], combined_2d[n_samples:]

    def _project_and_plot_centroids(
            self,
            ax: plt.Axes,
            centroids_2d: Optional[np.ndarray],
            centroid_labels: np.ndarray,
            palette: Union[str, dict],
            min_vals: Optional[np.ndarray] = None,
            max_vals: Optional[np.ndarray] = None,
        ):
        if centroids_2d is None:
            return

        c_2d = centroids_2d.copy()

        if self.space == Space.HYPERBOLIC:
            c_2d = self.project_to_poincare(c_2d)
        elif self.space == Space.SPHERICAL and min_vals is not None and max_vals is not None:
            c_2d = 2 * (c_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            c_2d = c_2d / (np.max(np.linalg.norm(c_2d, axis=1, keepdims=True)) + 1e-8)

        num_centroids = c_2d.shape[0]
        centroid_colors = []

        if isinstance(palette, dict):
            for idx in range(num_centroids):
                class_name = UnifiedLabelMap.get_label_name(int(centroid_labels[idx]))
                if class_name == "NORMAL_NEW":
                    class_name = "HEALTHY_NEW"
                to_merge_amd = ["CNV1", "CNV2", "CNV3", "GA", "IAMD"]
                if class_name in to_merge_amd and "AMD" in palette:
                    class_name = "AMD"
                elif class_name in ["CNV1", "CNV2", "CNV3"] and "CNV" in palette:
                    class_name = "CNV"
                centroid_colors.append(palette.get(class_name, "#333333"))
        else:
            sns_colors = sns.color_palette(palette, 20)
            for idx in range(num_centroids):
                centroid_colors.append(sns_colors[int(centroid_labels[idx]) % len(sns_colors)])

        for i in range(num_centroids):
            ax.scatter(
                c_2d[i, 0], c_2d[i, 1],
                color=centroid_colors[i],
                marker="*",
                s=100,
                edgecolor="black",
                linewidth=1.0,
                zorder=100,
                label="Centroids" if i == 0 else "",
            )
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles=handles, labels=labels, loc="upper left", bbox_to_anchor=(1.05, 1))


    def plot_confusion_matrix_gcd(self, targets: np.ndarray, predictions: np.ndarray, path: str):
        D = max(predictions.max(), targets.max()) + 1
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(predictions.size):
            w[predictions[i], targets[i]] += 1
        row_ind, col_ind = linear_sum_assignment(w.max() - w)

        match_map = {row: col for row, col in zip(row_ind, col_ind)}
        remapped_preds = np.array([match_map.get(p, p) for p in predictions])

        # CNV remap
        targets, remapped_preds = self._fold_kermany_cnv_into_subtypes(targets, remapped_preds)

        unique_targets = np.unique(targets)
        cm = confusion_matrix(targets, remapped_preds, labels=unique_targets, normalize="true")

        tick_names = [self.combined_class_names[t] for t in unique_targets]
        df_cm = pd.DataFrame(cm, index=tick_names, columns=tick_names)

        plt.figure(figsize=(12, 10))
        sns.heatmap(df_cm, annot=True, fmt=".2f", cmap="Purples", cbar=True)
        plt.title(f"GCD Matched Confusion Matrix\n{self.experiment}", fontsize=12, fontweight="bold")
        plt.ylabel("True Label")
        plt.xlabel("Matched Cluster Label")

        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches="tight", dpi=300)
        plt.close()


    def plot_embeddings(
            self,
            embs: np.ndarray,
            labels: np.ndarray,
            path: str,
            sources: Union[np.ndarray, list],
            centroids_high: Optional[np.ndarray] = None,
            centroid_labels: Optional[np.ndarray] = None,
            title: str = "GCD Embedding Projection",
        ):
        embs_2d, centroids_2d = self._project_data_and_centroids_together(embs, centroids_high)
        fig, ax = plt.subplots(figsize=(12, 10))

        min_vals, max_vals = None, None
        if self.space == Space.HYPERBOLIC:
            embs_2d = self.project_to_poincare(embs_2d)
            # boundary_radius = 1.0 / np.sqrt(self.hyp_c)
            zoom_radius = np.max(np.linalg.norm(embs_2d, axis=1))
            self._setup_circular_boundary(ax, radius=zoom_radius)
        elif self.space == Space.SPHERICAL:
            min_vals, max_vals = embs_2d.min(axis=0, keepdims=True), embs_2d.max(axis=0, keepdims=True)
            embs_2d = 2 * (embs_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            embs_2d = embs_2d / (np.max(np.linalg.norm(embs_2d, axis=1, keepdims=True)) + 1e-8)
            self._setup_circular_boundary(ax)

        class_names_list = self._get_gcd_class_names(labels)
        source_split = self._process_source_split(labels, sources)

        df_plot = pd.DataFrame({
            "x": embs_2d[:, 0], "y": embs_2d[:, 1],
            "Label": class_names_list,
            "Data_Source": source_split,
        })

        unique_classes = sorted(list(set(class_names_list)))
        tab20_colors = sns.color_palette("tab20", len(unique_classes))
        explicit_class_palette = {cls: color for cls, color in zip(unique_classes, tab20_colors)}

        sns.scatterplot(
            data=df_plot, x="x", y="y", hue="Label", style="Data_Source",
            markers=self.source_markers, palette=explicit_class_palette,
            s=25, alpha=0.8, edgecolor="none", ax=ax,
        )

        self._project_and_plot_centroids(
            ax, centroids_2d, centroid_labels,
            palette=explicit_class_palette, min_vals=min_vals, max_vals=max_vals,
        )
        self._finalize_plot(ax, path, title)

    def plot_embeddings_amd_grouped(
            self,
            embs: np.ndarray,
            labels: np.ndarray,
            path: str,
            sources: Union[np.ndarray, list],
            centroids_high: Optional[np.ndarray] = None,
            centroid_labels: Optional[np.ndarray] = None,
            title: str = "AMD Grouped Projection",
        ):

        # Merge AMD sub-class centroids
        if centroids_high is not None and centroid_labels is not None:
            centroids_high, centroid_labels = self._merge_amd_centroids(
                centroids_high, centroid_labels
            )

        embs_2d, centroids_2d = self._project_data_and_centroids_together(embs, centroids_high)
        fig, ax = plt.subplots(figsize=(12, 10))

        min_vals, max_vals = None, None
        if self.space == Space.HYPERBOLIC:
            embs_2d = self.project_to_poincare(embs_2d)
            zoom_radius = np.max(np.linalg.norm(embs_2d, axis=1))
            self._setup_circular_boundary(ax, radius=zoom_radius)
        elif self.space == Space.SPHERICAL:
            min_vals = embs_2d.min(axis=0, keepdims=True)
            max_vals = embs_2d.max(axis=0, keepdims=True)
            embs_2d = 2 * (embs_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            embs_2d = embs_2d / (np.max(np.linalg.norm(embs_2d, axis=1, keepdims=True)) + 1e-8)
            self._setup_circular_boundary(ax)

        original_names = self._get_gcd_class_names(labels)
        to_merge = self.amd_group_labels
        new_names = ["AMD" if n.upper() in to_merge else n.upper() for n in original_names]
        source_split = self._process_source_split(labels, sources)

        df_plot = pd.DataFrame({
            "x": embs_2d[:, 0], "y": embs_2d[:, 1],
            "Group": new_names,
            "Original": original_names,
            "Data_Source": source_split,
        })

        sns.scatterplot(
            data=df_plot, x="x", y="y", hue="Group", style="Data_Source",
            markers=self.source_markers, palette=self.custom_palette,
            s=30, alpha=0.8, edgecolor="none", ax=ax,
        )

        self._project_and_plot_centroids(
            ax, centroids_2d, centroid_labels,
            palette=self.custom_palette, min_vals=min_vals, max_vals=max_vals,
        )
        self._finalize_plot(ax, path, title)

    def _merge_amd_centroids(
            self,
            centroids_high: np.ndarray,
            centroid_labels: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
        """
        Merge centroids whose class names belong to the AMD group into a single
        centroid (geometry-aware mean), keeping all non-AMD centroids untouched.
        Returns (new_centroids_high, new_centroid_labels).
        """
        to_merge = self.amd_group_labels  # ["CNV1","CNV2","CNV3","GA","IAMD"]

        amd_mask = []
        amd_group_id = None
        for lbl in centroid_labels:
            name = UnifiedLabelMap.get_label_name(int(lbl))
            if name == "NORMAL_NEW":
                name = "HEALTHY_NEW"
            is_amd = name.upper() in to_merge
            amd_mask.append(is_amd)
            if is_amd and amd_group_id is None:
                amd_group_id = int(lbl)
        amd_mask = np.asarray(amd_mask, dtype=bool)

        # No AMD subtypes present -> nothing to merge
        if not np.any(amd_mask):
            return centroids_high, centroid_labels

        non_amd_centroids = centroids_high[~amd_mask]
        non_amd_labels = centroid_labels[~amd_mask]

        amd_points = centroids_high[amd_mask]

        # Geometry-aware mean of the AMD centroids
        if self.space == Space.EUCLIDEAN:
            merged = amd_points.mean(axis=0)
        elif self.space == Space.SPHERICAL:
            mean_vec = amd_points.mean(axis=0)
            merged = mean_vec / (np.linalg.norm(mean_vec) + 1e-9)
        elif self.space == Space.HYPERBOLIC:
            pts_t = torch.tensor(amd_points, dtype=torch.float32)
            mu = pts_t[0].clone()
            for _ in range(10):
                tangent = self.manifold.logmap(mu.unsqueeze(0), pts_t)
                grad = tangent.mean(dim=0)
                mu_next = self.manifold.projx(self.manifold.expmap(mu, grad))
                if self.manifold.dist(mu.unsqueeze(0), mu_next.unsqueeze(0)).mean().item() < 1e-5:
                    mu = mu_next
                    break
                mu = mu_next
            merged = mu.cpu().numpy()
        else:
            merged = amd_points.mean(axis=0)

        new_centroids = np.vstack([non_amd_centroids, merged[None, :]])
        new_labels = np.concatenate([non_amd_labels, np.array([amd_group_id])])
        return new_centroids, new_labels