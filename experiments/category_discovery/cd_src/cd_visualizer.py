import os

import numpy as np
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from scipy.optimize import linear_sum_assignment

from src.utils.enums import Space, NineClassesLabel, KermanyLabel
from src.visualizer import Visualizer, ModelWrapper, GradCAMVisualizer

class CategoryDiscoveryVisualizer(Visualizer):
    def __init__(self, space: Space, num_known_classes: int = 9, **kwargs):
        super().__init__(space=space, **kwargs)
        self.num_known_classes = num_known_classes
        
        # Combined label mapping
        self.known_names = [c.name.upper() for c in NineClassesLabel]
        self.novel_names = [f"{c.name.upper()}_NEW" for c in KermanyLabel]
        self.combined_class_names = self.known_names + self.novel_names

        self.source_markers = {"Labeled": "o", "Unlabeled": "X"}

        unique_groups = [
            "AMD", "CNV", "DME", "DME_NEW", "HEALTHY", "HEALTHY_NEW", 
            "RVO", "STARGARDT", "DRUSEN_NEW", "CNV_NEW"
        ]
        tab10_colors = sns.color_palette("tab10", len(unique_groups))
        self.custom_palette = {group: color for group, color in zip(unique_groups, tab10_colors)}

    def _get_gcd_class_names(self, labels: np.ndarray) -> list:
        """Map indices to Old or New class strings safely."""
        mapped_names = []
        for label in labels:
            label_idx = int(label)
            if label_idx < self.num_known_classes:
                mapped_names.append(self.known_names[label_idx])
            else:
                # Adjust index offset for the novel class list
                novel_idx = label_idx - self.num_known_classes
                name = self.novel_names[novel_idx]
                if novel_idx < len(self.novel_names):
                    # Remap NORMAL_NEW to HEALTHY_NEW string name
                    if name == "NORMAL_NEW":
                        name = "HEALTHY_NEW"
                    mapped_names.append(name)
                else:
                    mapped_names.append(f"CLUSTER_{label_idx}")
        return mapped_names

    def _get_data_source_split(self, class_names: list) -> list:
        """Helper to explicitly tag strings into Labeled vs Unlabeled categories."""
        return ["Unlabeled" if (name.endswith("_NEW") or name.startswith("CLUSTER_")) 
                else "Labeled" for name in class_names]
    

    def plot_embeddings(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "GCD Embedding Projection"):

        embs_2d = self._prepare_2d_embeddings(embs)
        fig, ax = plt.subplots(figsize=(12, 10))
        
        if self.space == Space.HYPERBOLIC:
            embs_2d = self.project_to_poincare(embs_2d)
            zoom_radius = np.max(np.linalg.norm(embs_2d, axis=1))
            self._setup_circular_boundary(ax, radius=zoom_radius)
        elif self.space == Space.SPHERICAL:
            min_vals, max_vals = embs_2d.min(axis=0, keepdims=True), embs_2d.max(axis=0, keepdims=True)
            embs_2d = 2 * (embs_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            embs_2d = embs_2d / (np.max(np.linalg.norm(embs_2d, axis=1, keepdims=True)) + 1e-8)
            self._setup_circular_boundary(ax)

        class_names_list = self._get_gcd_class_names(labels)
        source_split = self._get_data_source_split(class_names_list)
        
        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Label': class_names_list,
            'Data_Source': source_split,
        })

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Label',style='Data_Source',
                        markers=self.source_markers, palette='tab20', 
                        s=25, alpha=0.8, edgecolor='none', ax=ax)
        
        self._finalize_plot(ax, path, title)

    def plot_confusion_matrix_gcd(self, targets: np.ndarray, predictions: np.ndarray, path: str):
        # Map cluster predictions to true targets using Hungarian algorithm
        D = max(predictions.max(), targets.max()) + 1
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(predictions.size):
            w[predictions[i], targets[i]] += 1
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        
        # Remap predictions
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

    def plot_embeddings_amd_grouped(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "AMD Grouped Projection"):
        embs_2d = self._prepare_2d_embeddings(embs)
        fig, ax = plt.subplots(figsize=(12, 10))
        
        if self.space == Space.HYPERBOLIC:
            embs_2d = self.project_to_poincare(embs_2d)
            r = np.linalg.norm(embs_2d, axis=1)
            zoom_radius = np.max(r)
            self._setup_circular_boundary(ax, radius=zoom_radius)

        elif self.space == Space.SPHERICAL:
            # Min-Max Normalization
            min_vals = embs_2d.min(axis=0, keepdims=True)
            max_vals = embs_2d.max(axis=0, keepdims=True)

            embs_2d = 2 * (embs_2d - min_vals) / (max_vals - min_vals + 1e-8) - 1
            
            # Scale max
            max_norms = np.max(np.linalg.norm(embs_2d, axis=1, keepdims=True))
            embs_2d = embs_2d / (max_norms + 1e-8) 
            self._setup_circular_boundary(ax)

        # Logic for AMD Merging
        original_names = self._get_gcd_class_names(labels)
        to_merge = ["CNV1", "CNV2", "CNV3", "GA", "IAMD"]
        new_names = ["AMD" if n.upper() in to_merge else n.upper() for n in original_names]
        source_split = self._get_data_source_split(original_names)

        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Group': new_names,
            'Original': original_names,
            'Data_Source': source_split
        })

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Group', style='Data_Source',
                        markers=self.source_markers, palette=self.custom_palette,
                        s=30, alpha=0.8, edgecolor='none', ax=ax)
        
        self._finalize_plot(ax, path, title)

    
    def plot_embeddings_intersection_classes(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "GCD Intersection Embedding Projection"):
        """Plots the intersection classes projection CNV2, CNV3 (grouped as CNV), DME, DME_NEW, HEALTHY_NEW, and HEALTHY."""
        embs_2d = self._prepare_2d_embeddings(embs)
        class_names_list = np.array(self._get_gcd_class_names(labels))

        allowed_targets = {"CNV1", "CNV2", "CNV3", "CNV_NEW", "DME", "DME_NEW", "HEALTHY_NEW", "HEALTHY"}
        

        mask = np.isin(class_names_list, list(allowed_targets))
        if not np.any(mask):
            print(f"[Warning]: No matching data points found for subset plotting.")
            return

        filtered_embs = embs_2d[mask]
        filtered_names = class_names_list[mask]
        source_split = self._get_data_source_split(list(filtered_names))

        fig, ax = plt.subplots(figsize=(12, 10))
        
        if self.space == Space.HYPERBOLIC:
            filtered_embs = self.project_to_poincare(filtered_embs)
            zoom_radius = np.max(np.linalg.norm(filtered_embs, axis=1)) if len(filtered_embs) > 0 else 1.0
            self._setup_circular_boundary(ax, radius=zoom_radius)

        elif self.space == Space.SPHERICAL:
            min_vals, max_vals = filtered_embs.min(axis=0, keepdims=True), filtered_embs.max(axis=0, keepdims=True)
            filtered_embs = 2 * (filtered_embs - min_vals) / (max_vals - min_vals + 1e-8) - 1
            filtered_embs = filtered_embs / (np.max(np.linalg.norm(filtered_embs, axis=1, keepdims=True)) + 1e-8)
            self._setup_circular_boundary(ax)

        # Group CNV subclasses 'CNV'
        grouped_names = ["CNV" if n in ["CNV1", "CNV2", "CNV3"] else n for n in filtered_names]

        df_plot = pd.DataFrame({
            'x': filtered_embs[:, 0], 'y': filtered_embs[:, 1],
            'Group': grouped_names,
            'Original': filtered_names,
            'Data_Source': source_split
        })

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Group', style='Data_Source', 
                        markers=self.source_markers, palette=self.custom_palette, 
                        s=35, alpha=0.8, edgecolor='none', ax=ax)
        
        self._finalize_plot(ax, path, title)