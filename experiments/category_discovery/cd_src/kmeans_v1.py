"""
References:
    HyperbolicKMeans adapted from:
    https://github.com/drewwilimitis/hyperbolic-learning
"""
from __future__ import annotations

import torch
import numpy as np
from typing import Optional
from loguru import logger

from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from geoopt.manifolds import PoincareBall

from src.utils.enums import Space


class EuclideanKMeans(BaseEstimator, ClusterMixin):
    """Semi supervised Euclidean KMeans."""
    def __init__(
        self,
        n_clusters: int = 10,
        max_iter: int = 100,
        tol: float = 1e-5,
        device: str = "cpu",
    ):
        
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.device = device
    
    
    def distance(self,x,y):
        return np.linalg.norm(x[:, np.newaxis, :] - y[np.newaxis, :, :], axis=2)
    
    def init_centroids(self,X, y=None):
        n_samples, n_features = X.shape
        if y is not None:
            self.centroids_ = np.zeros((self.n_clusters, n_features))
            for k in range(self.n_clusters):
                labeled_mask = (y == k)
                if np.any(labeled_mask):
                    self.centroids_[k] = X[labeled_mask].mean(axis=0)
                else:
                    self.centroids_[k] = X[np.random.randint(0, n_samples)]
        else:
            indices = np.random.choice(n_samples, self.n_clusters, replace=False)
            self.centroids_ = X[indices]

    def fit(self, X, y=None):
        if y is not None:
            X, y = check_X_y(X, y, accept_sparse=False, dtype=[np.float32, np.float64])
        else:
            X = check_array(X, accept_sparse=False, dtype=[np.float32, np.float64])
            
        n_samples, n_features = X.shape

        self.init_centroids(X,y)

        for epoch in range(self.max_iter):
            old_centroids = self.centroids_.copy()

            # E-step
            distances = self.distance(X, self.centroids_)
            labels = np.argmin(distances, axis=1)

            # Labeled data
            if y is not None:
                labeled_indices = (y != -1) # unlabeled = -1
                labels[labeled_indices] = y[labeled_indices]

            # M-step
            for k in range(self.n_clusters):
                cluster_mask = (labels == k)
                if np.any(cluster_mask):
                    self.centroids_[k] = X[cluster_mask].mean(axis=0)
                
            # Convergence
            center_shift = np.linalg.norm(self.centroids_ - old_centroids)
            min_distances = np.min(distances, axis=1)
            self.inertia_ = np.sum(min_distances ** 2)

            logger.debug(
                f"[EuclideanKMeans] Iter={epoch} | "
                f"Shift={center_shift:.6f} | "
                f"Inertia={self.inertia_:.4f}"
            )

            if center_shift < self.tol:
                logger.debug(f"[EuclideanKMeans] Converged at iter={epoch}")
                break
        
        self.labels_ = labels
        self.n_features_in_ = n_features
        self.cluster_centers_ = self.centroids_
        return self
    
    def predict(self, X):
        check_is_fitted(self, attributes=["centroids_"])
        X = check_array(X, accept_sparse=False, dtype=[np.float32, np.float64])
        distances = self.distance(X, self.centroids_)
        return np.argmin(distances, axis=1)
    

class SphericalKMeans(BaseEstimator, ClusterMixin):
    """Semi supervised Spherical KMeans."""
    def __init__(
        self,
        n_clusters: int = 10,
        max_iter: int = 100,
        tol: float = 1e-5,
        device: str = "cpu",
    ):
        
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.device = device

    def distance(self, x, y):
        # Cosine distance: 1 - Cosine Similarity
        return 1.0 - np.matmul(x, y.T)
    
    def _normalize(self, x):
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms) # Avoid division by zero
        return x / norms
    
    def init_centroids(self, X, y=None):
        n_samples, n_features = X.shape
        if y is not None:
            self.centroids_ = np.zeros((self.n_clusters, n_features))
            for k in range(self.n_clusters):
                labeled_mask = (y == k)
                if np.any(labeled_mask):
                    mean_vector = X[labeled_mask].mean(axis=0)
                    self.centroids_[k] = mean_vector / np.linalg.norm(mean_vector)
                else:
                    self.centroids_[k] = X[np.random.randint(0, n_samples)]
        else:
            indices = np.random.choice(n_samples, self.n_clusters, replace=False)
            self.centroids_ = X[indices]
    def fit(self, X, y=None):
        if y is not None:
            X, y = check_X_y(X, y, accept_sparse=False, dtype=[np.float32, np.float64])
        else:
            X = check_array(X, accept_sparse=False, dtype=[np.float32, np.float64])
            
        n_samples, n_features = X.shape

        X = self._normalize(X) # Sanity check
        self.init_centroids(X,y)

        for epoch in range(self.max_iter):
            old_centroids = self.centroids_.copy()

            # E-step
            distances = self.distance(X, self.centroids_)
            labels = np.argmin(distances, axis=1)

            # Labeled data
            if y is not None:
                labeled_indices = (y != -1) # unlabeled = -1
                labels[labeled_indices] = y[labeled_indices]

            # M-step
            for k in range(self.n_clusters):
                cluster_mask = (labels == k)
                if np.any(cluster_mask):
                    mean_vector = X[cluster_mask].mean(axis=0)
                    self.centroids_[k] = mean_vector / (np.linalg.norm(mean_vector) + 1e-9)
                
            # Convergence
            center_shift = np.linalg.norm(self.centroids_ - old_centroids)
            min_distances = np.min(distances, axis=1)
            self.inertia_ = np.sum(min_distances ** 2)

            logger.debug(
                f"[SphericalKMeans] Iter={epoch} | "
                f"Shift={center_shift:.6f} | "
                f"Inertia={self.inertia_:.4f}"
            )

            if center_shift < self.tol:
                logger.debug(f"[SphericalKMeans] Converged at iter={epoch}")
                break
        
        self.labels_ = labels
        self.n_features_in_ = n_features
        self.cluster_centers_ = self.centroids_
        return self
    
    def predict(self, X):
        check_is_fitted(self, attributes=["centroids_"])
        X = check_array(X, accept_sparse=False, dtype=[np.float32, np.float64])
        
        # Pre-normalize test data
        X = self._normalize(X)

        distances = self.distance(X, self.centroids_)
        return np.argmin(distances, axis=1)



class HyperbolicKMeans(BaseEstimator, ClusterMixin):
    """Semi supervised Euclidean KMeans."""
    def __init__(
        self,
        n_clusters: int = 10,
        curvature: float = 1.0,
        max_iter: int = 100,
        tol: float = 1e-5,
        device: str = "cpu",
    ):
        
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.device = device
        self.curvature = curvature

        self.manifold = PoincareBall(c=self.curvature)

    def distance(self, x:torch.Tensor, y:torch.Tensor) -> torch.Tensor:
        return self.manifold.dist(x.unsqueeze(1), y.unsqueeze(0))
    
    def _frechet_mean(self, points: torch.Tensor, init: torch.Tensor, num_steps: int = 10, alpha: float = 1.0,):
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
    
    def init_centroids(self, X: torch.Tensor,y: torch.Tensor=None):
        n_samples, n_features = X.shape
        if y is not None:
            self.centroids_ = torch.zeros((self.n_clusters, n_features), dtype=torch.float32, device=self.device)
            
            for k in range(self.n_clusters):
                mask = (y == k)
                if torch.any(mask):
                    X_cluster = X[mask]
                    self.centroids_[k] = self._frechet_mean(X_cluster, init=X_cluster[0])
                else:
                    self.centroids_[k] = X[torch.randint(0, n_samples, (1,)).item()]
        else:
            indices = torch.randperm(n_samples)[:self.n_clusters]
            self.centroids_ = X[indices].clone()
        

    def fit(self, X, y=None):
        if y is not None:
            X, y = check_X_y(X, y, accept_sparse=False, dtype=[np.float32, np.float64])
        else:
            X = check_array(X, accept_sparse=False, dtype=[np.float32, np.float64])
            
        n_samples, n_features = X.shape
        
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_tensor = None if y is None else torch.tensor(y, dtype=torch.float32, device=self.device)

        self.init_centroids(X_tensor, y_tensor)

        with torch.no_grad():

            for epoch in range(self.max_iter):
                old_centroids = self.centroids_.clone()

                # E-step
                distances = self.distance(X_tensor, self.centroids_)
                labels = torch.argmin(distances, dim=1)

                # Labeled data
                if y is not None:
                    labeled_indices = (y_tensor != -1) # unlabeled = -1
                    labels[labeled_indices] = y_tensor[labeled_indices].long()

                # M-step
                for k in range(self.n_clusters):
                    mask = (labels == k)
                    if torch.any(mask):
                        self.centroids_[k] = self._frechet_mean(X_tensor[mask], init=self.centroids_[k])
                
                self.centroids_ = self.manifold.projx(self.centroids_)

                # Convergence
                center_shift = self.manifold.dist(self.centroids_, old_centroids).mean().item()
                min_distances = torch.min(distances, dim=1)[0]
                self.inertia_ = torch.sum(min_distances ** 2).item()

                logger.debug(
                        f"[HyperbolicKMeans] Iter={epoch} | "
                        f"Shift={center_shift:.6f} | "
                        f"Inertia={self.inertia_:.4f}"
                    )

                if center_shift < self.tol:
                    logger.debug(f"[DEBUG] [HyperbolicKMeans] Converged at iter={epoch}")
                    break
            
        self.cluster_centers_ = self.centroids_.cpu().numpy()
        self.labels_ = labels.cpu().numpy()
        self.n_features_in_ = n_features
        return self

class GeometricKMeans:
    def __init__(self, space: Space, n_clusters: int, **kwargs):

        self.space = space
        if space == Space.HYPERBOLIC:
            self.kmeans = HyperbolicKMeans(n_clusters=n_clusters,**kwargs)
        elif space == Space.SPHERICAL:
            # Sanity check: remove hyperbolic-specific
            kwargs.pop("curvature", None)
            self.kmeans = SphericalKMeans(n_clusters=n_clusters,**kwargs)
        elif space == Space.EUCLIDEAN:
            # Sanity check: remove hyperbolic-specific
            kwargs.pop("curvature", None)
            self.kmeans = EuclideanKMeans(n_clusters=n_clusters,**kwargs)
        else:
            raise ValueError(f"Unsupported space: {space}")
        
    def fit(self, X, y=None):
        return self.kmeans.fit(X, y)

    def predict(self, X):
        return self.kmeans.predict(X)

    @property
    def centroids(self):
        return self.kmeans.cluster_centers_

    @property
    def labels_(self):
        return self.kmeans.labels_