import torch
from torch import nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from loguru import logger
import numpy as np
from geoopt.manifolds import PoincareBall

from src.utils.geoopt_plusplus_math import hyperbolic_covariance
from src.utils.enums import TrainingMode, Space


def get_loss(cfg, training_mode: TrainingMode) -> nn.Module:
    space = Space(cfg.space.name)
    thau = getattr(cfg.space, "thau", 0.1)
    curvature = getattr(cfg.space, "curvature", 0.0)

    if training_mode == TrainingMode.SUPERVISED or training_mode == TrainingMode.SUPERVISED3D:
        # Cross entropy loss is invariant of the manifold
        logger.info("Using CrossEntropyLoss for Supervised Classification")
        return CrossEntropyLoss()
    
    elif training_mode == TrainingMode.CONTRASTIVE:
        reg_type = getattr(cfg.optimizer, "regularization", None)
        # Mapping for regularized losses
        base_params = {"space": space, "curvature": curvature, "thau": thau}
        reg_map = {
            "covariance": (PairwiseCELossRegularized, {"lambda_cov": 0.05}),
            "gw": (PairwiseCELossRegularizedGW, {"lambda_cov": 0.05, "lambda_gw": 0.1})
        }
        if not reg_type:
            logger.info(f"Using PairwiseCELoss for {space.value} space")
            return PairwiseCELoss(space=space, curvature=curvature, thau=thau)
        
        if reg_type in reg_map:
            loss_cls, extra_params = reg_map[reg_type]
            logger.info(f"Mode: CONTRASTIVE | Space: {space.value} | Regularization: {reg_type}")
            return loss_cls(**base_params, **extra_params)
        
        raise ValueError(
            f"Unsupported regularization type: '{reg_type}'. "
            f"Supported types: {list(reg_map.keys())}"
        )
        
    elif training_mode == TrainingMode.SIMSIAM:
        logger.info(f"Using SimSiam Negative Similarity Loss for {space.value}")
        return ProjectorSimSiamLoss(space=space, curvature=curvature, thau=thau)

    raise NotImplementedError(f"Training mode '{training_mode}' is not implemented in get_loss.")

class PairwiseCELoss(nn.Module): 
    """
    Contrastive Loss geometry aware.
    """
    def __init__(self, space: Space, thau: float = 0.1, curvature: float = 1.0):
        super().__init__()
        self.space = space
        self.thau = thau
        
        if self.space == Space.HYPERBOLIC:
            self.manifold = PoincareBall(c=curvature)
        else:
            self.manifold = None

    def _get_similarity_matrix(self, x: torch.Tensor, y: torch.Tensor):
        if self.manifold:
            # For Hyperbolic, negative distance as a proxy for similarity
            # unsqueeze(1) and unsqueeze(0) creates the pairwise distance matrix [B, B]
            dist = self.manifold.dist(x.unsqueeze(1), y.unsqueeze(0))
            return -dist 
        else:
            # Dot Product for euclidean
            # Cosine Similarity for spherical
            # Normalization done in the Projector
            return torch.matmul(x,y.t()) 
    
    
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        bsize = x.shape[0]
        device = x.device
        
        target = torch.arange(bsize, device=device)
        # Mask self-similarity on the diagonal
        eye_mask = torch.eye(bsize, device=device) * 1e9

        sim_xx = self._get_similarity_matrix(x, x) / self.thau - eye_mask
        sim_xy = self._get_similarity_matrix(x, y) / self.thau

        # Standard InfoNCE / NT-Xent structure
        logits = torch.cat([sim_xy, sim_xx], dim=1) 
        
        # Stability trick: subtract max logits
        logits = logits - logits.max(1, keepdim=True)[0].detach()
        loss = F.cross_entropy(logits, target) # cross entropy is manifold invariant
        
        with torch.no_grad():
            acc = (logits.argmax(dim=1) == target).float().mean().item()

            # Positive pairs vs Negative pairs separation
            # logits01 diagonal= the positive pairs
            pos_sim = torch.diag(sim_xy) 
            
            stats = {
                "logits/acc": acc,
                "sim/pos_mean": pos_sim.mean().item(),  # if value too high and logits/acc low -> COLLAPSE
                "sim/diff": (pos_sim.mean() - sim_xy.mean()).item(),# Contrastive Gap. Low -> model fails to distinguish the augmented view
            }
        
        return loss, stats
    
class PairwiseCELossRegularized(PairwiseCELoss): 
    """
    Contrastive Loss + Covariance Regularization geometry aware.
    """
    def __init__(self, space: Space, thau: float = 0.1, curvature: float = 1.0, lambda_cov: float = 0.05):
        super().__init__(space, thau, curvature)
        self.lambda_cov = lambda_cov
        self.k = -abs(curvature) if self.space == Space.HYPERBOLIC else None

    def _off_diagonal(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts off-diagonal elements from a square matrix."""
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()  

    def compute_covariance_loss(self, x: torch.Tensor, y: torch.Tensor = None):
        """
        Computes regularization to prevent dimensional collapse.
        - Euclidean: Penalizes off-diagonal correlations.
        - Hyperbolic: Uses HCov to maximize dependency between augmented views.
        """
        
        
        if self.manifold:
            # In Hyperbolic space, goal is to maximize the dependency (HCov) between augmented views X and Y.
            hcov, _ = hyperbolic_covariance(x, y, k=self.k)
            return -hcov # Return negative HCov because thus minimize the loss.
        else:  
            N, D = x.shape
            # Standard Cross Correltation (Barlow Twins)
            x_centered = x - x.mean(dim=0)
            y_centered = y - y.mean(dim=0)

            corr = torch.matmul(x_centered.t(), y_centered) / (N - 1)
            diag = torch.diag(corr)
            on_diag_loss = (diag - 1).pow(2).sum()

            off_diag = self._off_diagonal(corr)
            off_diag_loss = off_diag.pow(2).sum()
            
            return (on_diag_loss + off_diag_loss) / D
        
    
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Pairwise Contrastive Loss
        ce_loss, stats = super().forward(x, y)
        
        # Covariance Regularization
        cov_loss = self.compute_covariance_loss(x, y)
        
        total_loss = ce_loss + self.lambda_cov * cov_loss

        stats.update({
            "loss/ce": ce_loss.item(),
            "loss/cov": cov_loss.item(),
            "loss/total_reg": total_loss.item()
        })
        
        return total_loss, stats

class PairwiseCELossRegularizedGW(PairwiseCELossRegularized): 
    """
    Contrastive Loss + Covariance + Gromov-wasserstein Regularization (only on Hyperbolic space) geometry aware.
    """
    def __init__(self, space: Space, thau: float = 0.1, curvature: float = 1.0, lambda_cov: float = 0.05, lambda_gw: float = 0.1):
        super().__init__(space, thau, curvature, lambda_cov)
        self.lambda_gw = lambda_gw

    def compute_gw_loss(self, z_e: torch.Tensor, z_h: torch.Tensor) -> torch.Tensor:
        """
        Computes the Gromov-Wasserstein discrepancy between Euclidean 
        and Hyperbolic distances.
        """
        # Pairwise Euclidean Distances
        # Using squared Euclidean distance as the ground metric for source
        dist_e = torch.cdist(z_e, z_e, p=2)
        
        if self.manifold:
            # Pairwise Hyperbolic Distances
            dist_h = self.manifold.dist(z_h.unsqueeze(1), z_h.unsqueeze(0))
        else:
            dist_h = torch.cdist(z_h, z_h, p=2)
        
        # Normalize distance matrices
        dist_e = dist_e / (dist_e.max() + 1e-8)
        dist_h = dist_h / (dist_h.max() + 1e-8)
        
        # GW Loss: Mean Squared Error between distance distributions
        gw_loss = F.mse_loss(dist_e, dist_h)
        
        return gw_loss
       
    def forward(self, f_x: torch.Tensor, f_y: torch.Tensor, z_x: torch.Tensor, z_y: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            f_x: Euclidean features from the backbone of view 1
            f_y: Euclidean features from the backbone of view 1
            z_x: Hyperbolic embeddings of view 1
            z_y: Hyperbolic embeddings of view 2
        """

        # Pairwise Covariance Loss from the parent class
        total_loss, stats = super().forward(z_x, z_y)
        
        # Compute GW Regularization for both views
        gw_loss_x = self.compute_gw_loss(f_x, z_x)
        gw_loss_y = self.compute_gw_loss(f_y, z_y)
        gw_loss = (gw_loss_x + gw_loss_y) / 2
        
        # Final weighted objective
        final_loss = total_loss + self.lambda_gw * gw_loss
        
        # Update statistics
        stats.update({
            "loss/gw": gw_loss.item(),
            "loss/total_reg_wg": final_loss.item()
            })
        return final_loss, stats
    
class ProjectorSimSiamLoss(nn.Module):
    """
    SimSiam loss adapted to project embeddings onto specific manifolds.
    """
    def __init__(self, space: Space, curvature: float = 1.0, thau: float = 0.1):
        super().__init__()
        self.space = space
        self.thau = thau
        
        if self.space == Space.HYPERBOLIC:
            self.manifold = PoincareBall(c=curvature)
        else:
            self.manifold = None

    def d_func(self, x: torch.Tensor, y: torch.Tensor):
        if self.manifold:
            # Minimize distance on the manifold
            return self.manifold.dist(x, y) / self.thau
        else:
            # Standard Negative Cosine Similarity
            p_norm = F.normalize(x, dim=-1)
            z_norm = F.normalize(y, dim=-1)
            return -(p_norm * z_norm).sum(dim=-1)
    
    def forward(self, p1: torch.Tensor, z1: torch.Tensor, p2: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Symmetrized loss with stop-gradient (detach) on z
        loss = (self.d_func(p1, z2.detach()).mean() + self.d_func(p2, z1.detach()).mean()) * 0.5
        
        stats = {
            "dist/mean": loss.item() * self.thau,
            "p/norm_mean": torch.norm(p1, dim=-1).mean().item()
        }

        return loss, stats

class CrossEntropyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss = self.ce_loss(outputs, targets)
        
        with torch.no_grad():
            preds = outputs.argmax(dim=-1)
            acc = (preds == targets).float().mean().item()
            stats = {"eval/accuracy": acc, "eval/loss": loss.item()}

        return loss, stats