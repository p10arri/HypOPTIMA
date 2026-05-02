from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from geoopt.manifolds import PoincareBall

from src.model.hyperbolic_linear import PoincareLinear
from src.utils.enums import Space


class EuclideanClassifier(nn.Module):
    """
    Standard linear classifier in Euclidean space.
    Centroids = weight matrix of linear layer.
    """
    def __init__(self, embed_dim: int, num_classes: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes

        self.fc = nn.Linear(embed_dim, num_classes, bias=False)

    def forward(self, x: torch.Tensor):
        logits = self.fc(x)
        return {
            "logits": logits,
            "centroids": self.fc.weight
        }
    

class SphericalClassifier(nn.Module):
    """
    Cosine similarity classifier on the unit sphere.

    Both embeddings and class centroids are L2-normalized.
    Logits are cosine similarities.
    """
    def __init__(self, embed_dim: int, num_classes: int, eps: float = 1e-8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.eps = eps

        self.fc = nn.Linear(embed_dim, num_classes, bias=False)

    def forward(self, x: torch.Tensor):
        centroids = F.normalize(self.fc.weight, p=2, dim=-1, eps=self.eps)

        logits = F.linear(x, centroids)

        return {
            "logits": logits,
            "centroids": centroids
        }
class HyperbolicClassifier(nn.Module):
    """
    Hyperbolic classifier using Poincare Linear layer.
    """
    def __init__(self, embed_dim: int, num_classes: int, c:float=1.0, out_split: int = 1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.ball = PoincareBall(c=c)
        
        self.fc = PoincareLinear(
            in_dim=embed_dim, 
            out_dim=num_classes, 
            out_split=out_split, 
            bias=True, 
            ball=self.ball
        )

    def forward(self, x: torch.Tensor):

        logits = self.fc(x)

        # In Poincare Linear, weight_v represents the directions of class hyperplanes
        # and weight_g represents their distances/scales.
        centroids = self.fc.weight_v

        return {
            "logits": logits,
            "centroids": centroids
        }

class Classifier(nn.Module):
    def __init__(self, space: Space, embed_dim: int, num_classes: int, curvature: float = 1.0):
        super().__init__()
        self.space = space

        if space == Space.EUCLIDEAN:
            self.classifier = EuclideanClassifier(embed_dim, num_classes)

        elif space == Space.SPHERICAL:
            self.classifier = SphericalClassifier(embed_dim, num_classes)

        elif space == Space.HYPERBOLIC:
            self.classifier = HyperbolicClassifier(embed_dim, num_classes, c=curvature)

        else:
            raise ValueError(f"Unsupported space: {space}")

    def forward(self, x: torch.Tensor):
        return self.classifier(x)

    @property
    def manifold(self):
        return getattr(self.classifier, "manifold", None)