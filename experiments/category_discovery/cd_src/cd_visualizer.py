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

    def _get_gcd_class_names(self, labels: np.ndarray) -> list:
        """Map indices to Old or New class strings safely using UnifiedLabelMap."""
        mapped_names = []
        for label in labels:
            label_idx = int(label)
            
            name = UnifiedLabelMap.get_label_name(label_idx)
            if name == "NORMAL_NEW":
                name = "HEALTHY_NEW"
                
            mapped_names.append(name)
        return mapped_names

    def map_labels_to_amd_grouped(self, labels_np: np.ndarray) -> np.ndarray:
        """Remaps labels so all individual AMD sub-classes share a single ID."""
        to_merge = self.amd_group_labels
        
        amd_group_id = None
        remapped_labels = labels_np.copy()
        
        # Identify a unified ID placeholder for all matching AMD subtypes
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
            # 'unlabeled' -> 'Unlabeled' and 'labeled' -> 'Labeled'
            return [str(s).capitalize() for s in sources]
        # Fallback
        known_ids = UnifiedLabelMap.get_known_labels() 
        source_split = []
        for label in labels:
            label_idx = int(label)
            if label_idx in known_ids:
                source_split.append("Labeled")
            else:
                source_split.append("Unlabeled")
        return source_split  
    

    def compute_true_centroids(
            self,
            embs: np.ndarray, 
            labels: np.ndarray, 
        ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes high-dimensional centroids using the correct geometry-aware mean 
        before projecting them to 2D.
        """
        def _frechet_mean(points: torch.Tensor, init: torch.Tensor, num_steps: int = 10, alpha: float = 1.0,):
            mu = init.clone()
            for _ in range(num_steps):
                tangent = self.manifold.logmap(mu.unsqueeze(0), points)

                # Riemann gradient
                grad = tangent.mean(dim=0)

                # Move along the manifold
                mu_next = self.manifold.expmap(mu, alpha * grad)
                mu_next = self.manifold.projx(mu_next)

                # Convergence check
                shift = self.manifold.dist(mu.unsqueeze(0),mu_next.unsqueeze(0)).mean()

                mu = mu_next
                if shift.item() < 1e-5:
                    break
            return mu
    
        unique_labels = np.unique(labels)
        centroids_high = []
        centroid_labels = []

        for label in unique_labels:
            mask = (labels == label)
            cluster_points = embs[mask]
            
            if self.space == Space.EUCLIDEAN:
                centroid = cluster_points.mean(axis=0)
                
            elif self.space == Space.SPHERICAL:
                mean_vec = cluster_points.mean(axis=0)
                centroid = mean_vec / (np.linalg.norm(mean_vec) + 1e-9)
                
            elif self.space == Space.HYPERBOLIC:
                points_t = torch.tensor(cluster_points, dtype=torch.float32)
                init_t = points_t[0]
                centroid_t = _frechet_mean(points_t, init=init_t)
                centroid = centroid_t.cpu().numpy()
                
            centroids_high.append(centroid)
            centroid_labels.append(label)

        return np.array(centroids_high), np.array(centroid_labels)

    def _project_data_and_centroids_together(self, embs_high: np.ndarray, centroids_high: Optional[np.ndarray]) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """
        UMAP projection of embeddings and centroids.
        """
        if centroids_high is None:
            return self._prepare_2d_embeddings(embs_high), None
            
        n_samples = embs_high.shape[0]
        combined_high = np.vstack([embs_high, centroids_high])
        combined_2d = self._prepare_2d_embeddings(combined_high)
        
        embs_2d = combined_2d[:n_samples]
        centroids_2d = combined_2d[n_samples:]
        
        return embs_2d, centroids_2d

    def _project_and_plot_centroids(
            self, 
            ax: plt.Axes, 
            centroids_2d: np.ndarray, 
            centroid_labels: np.ndarray,
            palette: Union[str, dict],
            min_vals: Optional[np.ndarray] = None, 
            max_vals: Optional[np.ndarray] = None
        ):
        """
        Projects high-dimensional centroids into 2D space.
        """
        if centroids_2d is None:
            return

        c_2d = centroids_2d.copy()
        
        if self.space == Space.HYPERBOLIC:
            c_2d = self.project_to_poincare(c_2d)
        elif self.space == Space.SPHERICAL and min_vals is not None and max_vals is not None:
            c_2d = 2 * (c_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            c_2d = c_2d / (np.max(np.linalg.norm(c_2d, axis=1, keepdims=True)) + 1e-8)

        # Color centoids by label
        num_centroids = c_2d.shape[0]
        centroid_colors = []

        if isinstance(palette, dict):
            for idx in range(num_centroids):
                label_id = int(centroid_labels[idx])
                class_name = UnifiedLabelMap.get_label_name(label_id)
                if class_name == "NORMAL_NEW":
                    class_name = "HEALTHY_NEW"
                
                # Check for grouped merge conditions matching plot_embeddings_amd_grouped
                to_merge_amd = ["CNV1", "CNV2", "CNV3", "GA", "IAMD"]
                if class_name in to_merge_amd and "AMD" in palette:
                    class_name = "AMD"
                elif class_name in ["CNV1", "CNV2", "CNV3"] and "CNV" in palette:
                    class_name = "CNV"
                
                color = palette.get(class_name, '#333333')
                centroid_colors.append(color)
        else:
            # Fallback for standard string palettes (like 'tab20')
            sns_colors = sns.color_palette(palette, 20)
            for idx in range(num_centroids):
                label_id = int(centroid_labels[idx])
                centroid_colors.append(sns_colors[label_id % len(sns_colors)])

        for i in range(num_centroids):
            ax.scatter(
                c_2d[i, 0], c_2d[i, 1],
                color=centroid_colors[i],
                marker='*',
                s=100,
                edgecolor='black',
                linewidth=1.0,
                zorder=100,
                label='Centroids' if i == 0 else ""
            )
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles=handles, labels=labels, loc='upper left', bbox_to_anchor=(1.05, 1))

    def plot_confusion_matrix_gcd(
            self, 
            targets: np.ndarray, 
            predictions: np.ndarray, 
            path: str
        ):
        D = max(predictions.max(), targets.max()) + 1
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(predictions.size):
            w[predictions[i], targets[i]] += 1
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        
        match_map = {row: col for row, col in zip(row_ind, col_ind)}
        remapped_preds = np.array([match_map.get(p, p) for p in predictions])

        unique_targets = np.unique(targets)
        cm = confusion_matrix(targets, remapped_preds, labels=unique_targets, normalize='true')
        
        tick_names = [self.combined_class_names[t] for t in unique_targets]
        df_cm = pd.DataFrame(cm, index=tick_names, columns=tick_names)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(df_cm, annot=True, fmt=".2f", cmap="Purples", cbar=True)
        plt.title(f"GCD Matched Confusion Matrix\n{self.experiment}", fontsize=12, fontweight='bold')
        plt.ylabel("True Label")
        plt.xlabel("Matched Cluster Label")
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

    def plot_embeddings(
            self, 
            embs: np.ndarray, 
            labels: np.ndarray, 
            path: str, 
            sources: Union[Union[np.ndarray, list]], 
            centroids_high: np.ndarray,
            centroid_labels: np.ndarray,
            title: str = "GCD Embedding Projection"
        ):
        embs_2d, centroids_2d = self._project_data_and_centroids_together(embs, centroids_high)
        fig, ax = plt.subplots(figsize=(12, 10))
        
        min_vals, max_vals = None, None
        if self.space == Space.HYPERBOLIC:
            embs_2d = self.project_to_poincare(embs_2d)
            boundary_radius = 1.0 / np.sqrt(self.hyp_c)
            self._setup_circular_boundary(ax, radius=boundary_radius)
        elif self.space == Space.SPHERICAL:
            min_vals, max_vals = embs_2d.min(axis=0, keepdims=True), embs_2d.max(axis=0, keepdims=True)
            embs_2d = 2 * (embs_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            embs_2d = embs_2d / (np.max(np.linalg.norm(embs_2d, axis=1, keepdims=True)) + 1e-8)
            self._setup_circular_boundary(ax)

        class_names_list = self._get_gcd_class_names(labels)
        source_split = self._process_source_split(labels, sources)
        
        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Label': class_names_list,
            'Data_Source': source_split,
        })

        unique_classes = sorted(list(set(class_names_list)))
        tab20_colors = sns.color_palette('tab20', len(unique_classes))
        explicit_class_palette = {cls: color for cls, color in zip(unique_classes, tab20_colors)}

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Label', style='Data_Source',
                        markers=self.source_markers, palette=explicit_class_palette, 
                        s=25, alpha=0.8, edgecolor='none', ax=ax)
        
        self._project_and_plot_centroids(ax, centroids_2d, centroid_labels, palette=explicit_class_palette, min_vals=min_vals, max_vals=max_vals)
        self._finalize_plot(ax, path, title)

    def plot_embeddings_amd_grouped(
            self, 
            embs: np.ndarray, 
            labels: np.ndarray, 
            path: str, 
            sources: Union[Union[np.ndarray, list]], 
            centroids_high: np.ndarray,
            centroid_labels: np.ndarray,
            title: str = "AMD Grouped Projection"
        ):
        embs_2d, centroids_2d = self._project_data_and_centroids_together(embs, centroids_high)
        fig, ax = plt.subplots(figsize=(12, 10))
        
        min_vals, max_vals = None, None
        if self.space == Space.HYPERBOLIC:
            embs_2d = self.project_to_poincare(embs_2d)
            r = np.linalg.norm(embs_2d, axis=1)
            zoom_radius = np.max(r)
            self._setup_circular_boundary(ax, radius=zoom_radius)
        elif self.space == Space.SPHERICAL:
            min_vals = embs_2d.min(axis=0, keepdims=True)
            max_vals = embs_2d.max(axis=0, keepdims=True)
            embs_2d = 2 * (embs_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            max_norms = np.max(np.linalg.norm(embs_2d, axis=1, keepdims=True))
            embs_2d = embs_2d / (max_norms + 1e-8) 
            self._setup_circular_boundary(ax)

        original_names = self._get_gcd_class_names(labels)
        to_merge = self.amd_group_labels
        new_names = ["AMD" if n.upper() in to_merge else n.upper() for n in original_names]
        source_split = self._process_source_split(labels, sources)

        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Group': new_names,
            'Original': original_names,
            'Data_Source': source_split
        })

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Group', style='Data_Source',
                        markers=self.source_markers, palette=self.custom_palette,
                        s=30, alpha=0.8, edgecolor='none', ax=ax)
        
        self._project_and_plot_centroids(
            ax, 
            centroids_2d, 
            centroid_labels, 
            palette=self.custom_palette,
            min_vals=min_vals, 
            max_vals=max_vals
        )
        self._finalize_plot(ax, path, title)
