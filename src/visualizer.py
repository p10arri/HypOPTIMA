import os
import numpy as np
import torch
from typing import Optional, Dict
from pathlib import Path
from loguru import logger

import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
import umap

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from geoopt.manifolds import PoincareBall
from src.utils.enums import Space, NineClassesLabel

import warnings

# random seed fixed for UMAP reproducibility
warnings.filterwarnings("ignore", message="n_jobs value 1 overridden to 1 by setting random_state")

class Visualizer:
    def __init__(self, space: Space, encoder_variant: Optional[str] = None, hyp_c: float = 1.0, simsiam=False, experiment: str = None):
        self.space = space
        self.encoder_variant = encoder_variant
        self.experiment = experiment if experiment else self._get_experiment_basename(simsiam)
        self.hyp_c = hyp_c
        
        # Initialize the manifold helper for Hyperbolic operations
        if self.space == Space.HYPERBOLIC:
            self.manifold = PoincareBall(c=self.hyp_c)
        else:
            self.manifold = None

    def _get_experiment_basename(self, is_simsiam: bool) -> str:
        prefix = "Simsiam" if is_simsiam else ""
        geo_map = {
            Space.HYPERBOLIC: "Hyp",
            Space.SPHERICAL: "Sph",
            Space.EUCLIDEAN: "Euc"
        }
        geo = geo_map.get(self.space, "")
        return f"{prefix}{geo}{self.encoder_variant or ''}"

    def project_to_poincare(self, embs_2d: np.ndarray) -> np.ndarray:
        """Correctly maps UMAP Hyperboloid output to Poincare Disk."""
        x, y = embs_2d[:, 0], embs_2d[:, 1]
        # z (time component) for the hyperboloid model: sum(x_i^2) - z^2 = -1/c
        z = np.sqrt(1/self.hyp_c + x**2 + y**2)
        
        # Projection formula: point = x_spatial / (1/sqrt(c) * z)
        denom = (1 / np.sqrt(self.hyp_c)) + z
        disk_x = x / denom
        disk_y = y / denom
        
        projected = np.stack([disk_x, disk_y], axis=1)
        
        # Safety clip (ensure points are within the radius R = 1/sqrt(c))
        max_radius = (1 - 1e-4) / np.sqrt(self.hyp_c)
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        factors = np.clip(max_radius / (norms + 1e-8), a_min=None, a_max=1.0)
        return projected * factors

    def _prepare_2d_embeddings(self, embs: np.ndarray) -> np.ndarray:
        """Helper to handle UMAP logic."""
        if embs.shape[1] <= 2:
            return embs
        if self.space == Space.HYPERBOLIC:
            reducer = umap.UMAP(
                n_components=2, 
                output_metric='hyperboloid', 
                n_neighbors=50, 
                min_dist=0.1, 
                random_state=42
            )
        elif self.space == Space.SPHERICAL:
            reducer = umap.UMAP(
                n_components=2, 
                metric='cosine', 
                n_neighbors=50, 
                min_dist=0.3, 
                densmap=True, 
                random_state=42
            )
        else:
            reducer = umap.UMAP(n_components=2, metric='euclidean', random_state=42)
            
        return reducer.fit_transform(embs)

    def plot_embeddings(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "Embedding Projection"):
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

        class_names_list = NineClassesLabel.to_name(labels)
        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Label': [name.upper() for name in class_names_list]
        })

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Label', palette='tab10', 
                        s=25, alpha=0.8, edgecolor='none', ax=ax)
        
        self._finalize_plot(ax, path, title)

    def plot_embeddings_amd_grouped(self, embs: np.ndarray, labels: np.ndarray, path: str, title: str = "AMD Grouped Projection"):
        embs_2d = self._prepare_2d_embeddings(embs)
        fig, ax = plt.subplots(figsize=(12, 10))
        
        if self.space == Space.HYPERBOLIC:
            # print("[DEBUG] max norm before proj:", np.linalg.norm(embs_2d, axis=1).max())
            embs_2d = self.project_to_poincare(embs_2d)
            # print("[DEBUG] max norm after proj:", np.linalg.norm(embs_disk, axis=1).max())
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
        original_names = NineClassesLabel.to_name(labels)
        to_merge = ["CNV1", "CNV2", "CNV3", "GA", "IAMD"]
        new_names = ["AMD" if n.upper() in to_merge else n.upper() for n in original_names]

        df_plot = pd.DataFrame({
            'x': embs_2d[:, 0], 'y': embs_2d[:, 1],
            'Group': new_names,
            'Original': original_names
        })

        sns.scatterplot(data=df_plot, x='x', y='y', hue='Group', style='Original',
                        palette='tab10', s=30, alpha=0.8, edgecolor='none', ax=ax)
        
        self._finalize_plot(ax, path, title)

    def _setup_circular_boundary(self, ax, radius=1.0):
        boundary = plt.Circle(
                (0, 0),
                radius,
                color="gray",
                fill=False,
                linewidth=2,
                linestyle="--",
                zorder=0
            )
        ax.add_patch(boundary)
        
        limit = radius * 1.1
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect('equal')
        ax.axis("off")

    def _finalize_plot(self, ax, path, title):
        subtitle = {Space.HYPERBOLIC: "Poincare Disk", Space.SPHERICAL: "Spherical", 
                    Space.EUCLIDEAN: "Euclidean"}.get(self.space, "")
        ax.set_title(f"{title}\n{self.experiment}: {subtitle}", fontsize=14, fontweight='bold')
        
        if self.space == Space.EUCLIDEAN:
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.axis("on")
            
        ax.legend(title='Classes', bbox_to_anchor=(1.05, 1), loc='upper left')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

    def plot_confusion_matrix(self, cm_norm: np.ndarray, class_names: list, path: str):
        df_cm = pd.DataFrame(cm_norm, index=class_names, columns=class_names)
        plt.figure(figsize=(10, 8))
        sns.heatmap(df_cm, annot=True, fmt=".2f", cmap="Blues")
        plt.title(f"Normalized CM: {self.experiment}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches='tight', dpi=300)
        plt.close()

    def plot_roc_auc(self, experiment_results: Dict[str, Dict[str, float]], path: str, title: str = "Per-Class ROC AUC"):
        """
        Plots ROC AUC per class. Handles both single and multi-experiment dictionaries.
        """
        data_list = []
        class_id_to_name = {i: name.upper() for i, name in enumerate(NineClassesLabel.class_names())}

        for exp_name, metrics in experiment_results.items():
            for key, value in metrics.items():
                if "roc_auc_class_" in key:
                    class_id = int(key.split("_")[-1])
                    class_name = class_id_to_name.get(class_id, f"Class {class_id}")
                    data_list.append({
                        "Experiment": exp_name,
                        "Class": class_name,
                        "Class_ID": class_id,
                        "ROC AUC": value
                    })

        if not data_list:
            return

        df = pd.DataFrame(data_list).sort_values("Class_ID")
        plt.figure(figsize=(18, 6))
        sns.set_style("whitegrid")
        
        # Histogram
        ax = sns.barplot(data=df, x="Class", y="ROC AUC", hue="Experiment", dodge=True)
        
        # Add values on top of bars
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9, rotation=45)

        plt.title(f"{title}", fontsize=18, fontweight="bold")
        plt.ylabel("ROC AUC Score")
        plt.xlabel("Class")
        plt.ylim(0.5, 1.1)
        plt.xticks(rotation=25)
        plt.subplots_adjust(top=0.9)

        plt.legend(title="Experiment", bbox_to_anchor=(1.02, 1), loc="upper left")

        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches="tight", dpi=300)
        plt.close()
    

# ---- GRADCAM----
# WRAPPER: GradCAM needs a Tensor output, not a dict.
        # We wrap the model to return the logits from the dict.
class ModelWrapper(torch.nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.model = original_model
    def forward(self, x):
        out = self.model(x)
        return out["logits"] 

class GradCAMVisualizer:
    def __init__(self, model, target_layers=None):
        self.model = ModelWrapper(model)
        self.model.eval()
        
        # Default target for ViT (timm/torchvision style): the last block's norm
        if target_layers is None:
            # Adjust this path based on your specific ViT architecture
            self.target_layers = [self.model.model.backbone.backbone.blocks[-1].norm1] # Wrapper -> GeometricModel -> Transformer Wrapper -> timm ViT -> blocks
        else:
            self.target_layers = target_layers

    @staticmethod
    def reshape_transform(tensor, height=14, width=14):
        result = tensor[:, 1 :  , :].reshape(tensor.size(0),
            height, width, tensor.size(2))
        result = result.transpose(2, 3).transpose(1, 2)
        return result

    def get_cam_image(self, input_tensor, rgb_img, target_category):
        """
        Generates the Grad-CAM overlay and returns it as an RGB numpy array.
        Used for grid comparisons.
        """
        targets = [ClassifierOutputTarget(target_category)]
        with GradCAM(model=self.model, 
                     target_layers=self.target_layers, 
                     reshape_transform=self.reshape_transform) as cam:
            
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
            visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
            return visualization

    def visualize_batch(self, dataloader, save_dir, device, experiment_name=None, num_samples=5, label_enum=None):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        count = 0
        inv_normalize = lambda x: x * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])

        for batch in dataloader:
            if count >= num_samples: break
            
            if isinstance(batch, (list, tuple)):
                images, labels = batch[0], batch[1]
            else:
                images = batch["img"]
                labels = batch["label"]

            if isinstance(images, list): images = images[0]
               
            images = images.to(device)
            labels = labels.to(device)
            
            with torch.no_grad():
                logits = self.model(images)
                preds = torch.argmax(logits, dim=1)

            for i in range(images.size(0)):
                if count >= num_samples: break

                input_tensor = images[i].unsqueeze(0)
                true_idx = labels[i].item()
                pred_idx = preds[i].item()
                is_correct = (true_idx == pred_idx)

                rgb_img = images[i].cpu().numpy().transpose(1, 2, 0)
                rgb_img = np.clip(inv_normalize(rgb_img), 0, 1)

                true_name = label_enum(true_idx).name if label_enum else true_idx
                pred_name = label_enum(pred_idx).name if label_enum else pred_idx
                status = "Correct" if is_correct else f"WRONG_Pred_{pred_name}"
                save_path = save_dir / f"sample_{count}_{true_name}_{status}.png"

                self.generate_cam(
                    input_tensor=input_tensor,
                    rgb_img=rgb_img,
                    save_path=str(save_path),
                    target_category=true_idx,
                    is_correct=is_correct,
                    pred_label=pred_name,
                    experiment_name=experiment_name
                )
                count += 1

    def generate_cam(self, input_tensor, rgb_img, save_path, target_category, is_correct=True, pred_label=None, experiment_name=None):
        visualization = self.get_cam_image(input_tensor, rgb_img, target_category)

        plt.figure(figsize=(8, 8))
        plt.imshow(visualization)
        plt.axis('off')
        
        color = 'green' if is_correct else 'red'
        target_category_name = NineClassesLabel.to_name(target_category)[0]

        title_text = f"{experiment_name if experiment_name else ''}\nTarget class: {target_category_name}\nStatus: {'Correct' if is_correct else f'Failed (Pred: {pred_label})'}"
        
        plt.title(title_text, fontsize=12, color=color, pad=10)
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        plt.close()