"""
References:
    Hyperbolic KMeans adapted from:
    https://github.com/drewwilimitis/hyperbolic-learning
"""
from __future__ import annotations

import torch
import numpy as np
from typing import Optional

from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans
from geoopt.manifolds import PoincareBall

from sklearn.preprocessing import normalize

from src.utils.enums import Space

class HyperbolicKMeans(BaseEstimator, ClusterMixin):
    """
    Hyperbolic KMeans using Geoopt's PoincareBall manifold.
    """

    def __init__(
        self,
        n_clusters: int = 10,
        curvature: float = 1.0,
        max_iter: int = 100,
        tol: float = 1e-5,
        verbose: bool = False,
        device: str = "cpu",
    ):
        super().__init__()

        self.n_clusters = n_clusters
        self.curvature = curvature
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.device = device

        self.manifold = PoincareBall(c=curvature)

        self.centroids = None
        self.labels_ = None

    def _init_centroids(self, X: torch.Tensor):
        idx = torch.randperm(X.size(0),device=X.device)[: self.n_clusters]
        self.centroids = X[idx].clone()

    def _distance_matrix(self, X: torch.Tensor, C: torch.Tensor) -> torch.Tensor:

        return self.manifold.dist(X.unsqueeze(1), C.unsqueeze(0))

    def _frechet_mean(self, points: torch.Tensor, init: torch.Tensor, num_steps: int = 10, alpha: float = 1.0,):

        mu = init.clone()
        for _ in range(num_steps):
            base = mu.unsqueeze(0).expand_as(points)
            tangent = self.manifold.logmap(base, points)

            grad = tangent.mean(dim=0)
            mu_next = self.manifold.expmap(mu, alpha * grad)

            mu_next = self.manifold.projx(mu_next)

            shift = self.manifold.dist(mu.unsqueeze(0),mu_next.unsqueeze(0)).mean()

            mu = mu_next
            if shift.item() < 1e-5:
                break
        return mu

    def fit(self, X, y=None):
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)

        X = X.float().to(self.device)

        with torch.no_grad():
            # ensure valid poincare points
            X = self.manifold.projx(X)

            # Initialized random centroids and assignment
            self._init_centroids(X)
            prev_shift = float("inf")
            for epoch in range(self.max_iter):

                # Assignment
                dist_matrix = self._distance_matrix(X, self.centroids)
                labels = torch.argmin(dist_matrix, dim=1)
                
                assigned_dist = dist_matrix[torch.arange(X.size(0), device=X.device), labels]
                self.inertia_ = assigned_dist.pow(2).sum().item()
                

                # Update
                new_centroids = []
                for k in range(self.n_clusters):
                    mask = labels == k
                    if mask.sum() == 0:
                        new_centroids.append(self.centroids[k])
                        continue

                    cluster_points = X[mask]
                    centroid_k = self._frechet_mean(cluster_points, self.centroids[k])

                    new_centroids.append(centroid_k)

                new_centroids = torch.stack(new_centroids, dim=0)

                # Convergence
                center_shift = self.manifold.dist(self.centroids, new_centroids).mean().item()
                self.centroids = self.manifold.projx(new_centroids)
                self.cluster_centers_ = self.centroids.detach().cpu().numpy()
                self.labels_ = labels.detach().cpu().numpy()

                if self.verbose:
                    print(
                        f"[HyperbolicKMeans] "
                        f"Iter={epoch} "
                        f"Shift={center_shift:.6f}"
                        f"Inertia={self.inertia_:.4f}"
                    )

                if center_shift < self.tol:
                    if self.verbose:
                        print(f"[HyperbolicKMeans] Converged at iter={epoch}")
                    break

        return self


    def predict(self, X):

        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)

        X = X.float().to(self.device)

        with torch.no_grad():
            X = self.manifold.projx(X)
            dist_matrix = self._distance_matrix(X, self.centroids)
            labels = torch.argmin(dist_matrix,dim=1)
        return labels.cpu().numpy()

class EuclideanKMeans(BaseEstimator, ClusterMixin):
    """
    Standard Euclidean KMeans wrapper.
    """

    def __init__(
        self,
        n_clusters: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
    ):
        self.n_clusters = n_clusters

        self.kmeans = KMeans(
            n_clusters=n_clusters,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            n_init="auto",
        )

        self.centroids = None
        self.labels_ = None

    def fit(self, X, y=None):
        self.kmeans.fit(X)

        self.centroids = self.kmeans.cluster_centers_
        self.labels_ = self.kmeans.labels_

        return self

    def predict(self, X):
        return self.kmeans.predict(X)
    

class SphericalKMeans(BaseEstimator, ClusterMixin):
    """
    Spherical KMeans using cosine similarity.
    """

    def __init__(
        self,
        n_clusters: int = 10,
        max_iter: int = 100,
        tol: float = 1e-5,
        random_state: Optional[int] = None,
        verbose: bool = False,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose

        self.centroids = None
        self.labels_ = None

    def _normalize(self, X):
        return normalize(X, norm="l2")

    def _init_centroids(self, X):
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(X), self.n_clusters, replace=False)
        self.centroids = X[idx].copy()

    def fit(self, X, y=None):
        X = self._normalize(X)
        self._init_centroids(X)

        for it in range(self.max_iter):
            # cosine similarity
            sim = X @ self.centroids.T
            labels = np.argmax(sim, axis=1)
            new_centroids = []

            for k in range(self.n_clusters):
                cluster_points = X[labels == k]
                if len(cluster_points) == 0:
                    new_centroids.append(self.centroids[k])
                    continue

                centroid = cluster_points.mean(axis=0)
                # project back to sphere
                centroid /= np.linalg.norm(centroid) + 1e-8
                new_centroids.append(centroid)

            new_centroids = np.stack(new_centroids)
            shift = np.linalg.norm(self.centroids - new_centroids)
            self.centroids = new_centroids
            self.labels_ = labels
            if self.verbose:
                print(f"[SphericalKMeans] Iter={it} Shift={shift:.6f}")

            if shift < self.tol:
                break

        return self

    def predict(self, X):
        X = self._normalize(X)
        sim = X @ self.centroids.T
        return np.argmax(sim, axis=1)


class GeometricKMeans:
    def __init__(self, space: Space, n_clusters: int, **kwargs):

        self.space = space
        if space == Space.HYPERBOLIC:
            self.kmeans = HyperbolicKMeans(n_clusters=n_clusters,**kwargs)
        elif space == Space.SPHERICAL:
            self.kmeans = SphericalKMeans(n_clusters=n_clusters,**kwargs)
        elif space == Space.EUCLIDEAN:
            self.kmeans = EuclideanKMeans(n_clusters=n_clusters,**kwargs)
        else:
            raise ValueError(f"Unsupported space: {space}")
        
    def fit(self, X, y=None):
        return self.kmeans.fit(X, y)

    def predict(self, X):
        return self.kmeans.predict(X)

    @property
    def centroids(self):
        return self.kmeans.centroids

    @property
    def labels_(self):
        return self.kmeans.labels_