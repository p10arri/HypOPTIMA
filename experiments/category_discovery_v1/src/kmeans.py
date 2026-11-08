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


def _kmeanspp_fill(X, centroids, filled, rng, dist_sq_fn):
    """
    In-place k-means++ seeding for rows of `centroids` where `filled` is False.

    dist_sq_fn(X, C) must return an (n_samples, n_existing) matrix of squared
    distances between every row of X and every row of C.
    """
    n_samples = X.shape[0]
    unfilled = np.where(~filled)[0]
    if len(unfilled) == 0:
        return

    if not filled.any():
        first_idx = rng.integers(0, n_samples)
        centroids[unfilled[0]] = X[first_idx]
        filled[unfilled[0]] = True
        unfilled = unfilled[1:]

    for k in unfilled:
        existing = centroids[filled]
        d2 = dist_sq_fn(X, existing).min(axis=1)
        # clip negative floating-point noise before the probability vector 
        d2 = np.clip(d2, a_min=0.0, a_max=None)
        d2_sum = d2.sum()
        probs = (d2 / d2_sum) if d2_sum > 0 else np.full(n_samples, 1.0 / n_samples)
        idx = rng.choice(n_samples, p=probs)
        centroids[k] = X[idx]
        filled[k] = True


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

    def distance(self, x, y):
        return np.linalg.norm(x[:, np.newaxis, :] - y[np.newaxis, :, :], axis=2)

    def init_centroids(self, X, y=None, rng: Optional[np.random.Generator] = None):
        rng = rng if rng is not None else np.random.default_rng()
        n_samples, n_features = X.shape
        self.centroids_ = np.zeros((self.n_clusters, n_features))
        # track which cluster slots already have a real (labeled-mean) centroid
        filled = np.zeros(self.n_clusters, dtype=bool)

        if y is not None:
            for k in range(self.n_clusters):
                labeled_mask = (y == k)
                if np.any(labeled_mask):
                    self.centroids_[k] = X[labeled_mask].mean(axis=0)
                    filled[k] = True

        _kmeanspp_fill(
            X, self.centroids_, filled, rng,
            dist_sq_fn=lambda X, C: np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2) ** 2,
        )

    def fit(self, X, y=None, rng: Optional[np.random.Generator] = None):
        if y is not None:
            X, y = check_X_y(X, y, accept_sparse=False, dtype=[np.float32, np.float64])
        else:
            X = check_array(X, accept_sparse=False, dtype=[np.float32, np.float64])

        n_samples, n_features = X.shape
        self.init_centroids(X, y, rng=rng)

        for epoch in range(self.max_iter):
            old_centroids = self.centroids_.copy()

            distances = self.distance(X, self.centroids_)
            labels = np.argmin(distances, axis=1)

            if y is not None:
                labeled_indices = (y != -1)
                labels[labeled_indices] = y[labeled_indices]

            for k in range(self.n_clusters):
                cluster_mask = (labels == k)
                if np.any(cluster_mask):
                    self.centroids_[k] = X[cluster_mask].mean(axis=0)

            center_shift = np.linalg.norm(self.centroids_ - old_centroids)
            # min_distances = np.min(distances, axis=1)
            # self.inertia_ = np.sum(min_distances ** 2)
            assigned_distances = distances[np.arange(n_samples), labels]
            self.inertia_ = np.sum(assigned_distances ** 2)

            logger.debug(
                f"[EuclideanKMeans] Iter={epoch} | Shift={center_shift:.6f} | Inertia={self.inertia_:.4f}"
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
        norms = np.where(norms == 0, 1, norms)
        return x / norms

    def init_centroids(self, X, y=None, rng: Optional[np.random.Generator] = None):
        rng = rng if rng is not None else np.random.default_rng()
        n_samples, n_features = X.shape
        self.centroids_ = np.zeros((self.n_clusters, n_features))
        filled = np.zeros(self.n_clusters, dtype=bool)

        if y is not None:
            for k in range(self.n_clusters):
                labeled_mask = (y == k)
                if np.any(labeled_mask):
                    mean_vector = X[labeled_mask].mean(axis=0)
                    self.centroids_[k] = mean_vector / np.linalg.norm(mean_vector)
                    filled[k] = True

        # k-means++ (cosine-distance variant) for un-anchored clusters
        _kmeanspp_fill(
            X, self.centroids_, filled, rng,
            dist_sq_fn=lambda X, C: (1.0 - np.matmul(X, C.T)),
        )

    def fit(self, X, y=None, rng: Optional[np.random.Generator] = None):
        if y is not None:
            X, y = check_X_y(X, y, accept_sparse=False, dtype=[np.float32, np.float64])
        else:
            X = check_array(X, accept_sparse=False, dtype=[np.float32, np.float64])

        n_samples, n_features = X.shape
        X = self._normalize(X)
        self.init_centroids(X, y, rng=rng)

        for epoch in range(self.max_iter):
            old_centroids = self.centroids_.copy()
            distances = self.distance(X, self.centroids_)
            labels = np.argmin(distances, axis=1)

            if y is not None:
                labeled_indices = (y != -1)
                labels[labeled_indices] = y[labeled_indices]

            for k in range(self.n_clusters):
                cluster_mask = (labels == k)
                if np.any(cluster_mask):
                    mean_vector = X[cluster_mask].mean(axis=0)
                    self.centroids_[k] = mean_vector / (np.linalg.norm(mean_vector) + 1e-9)

            center_shift = np.linalg.norm(self.centroids_ - old_centroids)
            # min_distances = np.min(distances, axis=1)
            # self.inertia_ = np.sum(min_distances ** 2)
            assigned_distances = distances[np.arange(n_samples), labels]
            self.inertia_ = np.sum(assigned_distances)

            logger.debug(
                f"[SphericalKMeans] Iter={epoch} | Shift={center_shift:.6f} | Inertia={self.inertia_:.4f}"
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
        frechet_clip_norm: Optional[float] = None,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.device = device
        self.curvature = curvature
        # optional per-point tangent-vector norm cap applied inside _frechet_mean
        self.frechet_clip_norm = frechet_clip_norm

        self.manifold = PoincareBall(c=self.curvature)

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.manifold.dist(x.unsqueeze(1), y.unsqueeze(0))

    def _frechet_mean(self, points: torch.Tensor, init: torch.Tensor, num_steps: int = 10, alpha: float = 1.0):
        mu = init.clone()
        for _ in range(num_steps):
            tangent = self.manifold.logmap(mu.unsqueeze(0), points)

            # clip each point's tangent-vector contribution before averaging
            if self.frechet_clip_norm is not None:
                norms = tangent.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                scale = (self.frechet_clip_norm / norms).clamp(max=1.0)
                tangent = tangent * scale

            grad = tangent.mean(dim=0)
            mu_next = self.manifold.expmap(mu, alpha * grad)
            mu_next = self.manifold.projx(mu_next)
            shift = self.manifold.dist(mu.unsqueeze(0), mu_next.unsqueeze(0)).mean()
            mu = mu_next
            if shift.item() < 1e-5:
                break
        return mu

    def init_centroids(self, X: torch.Tensor, y: torch.Tensor = None, generator: Optional[torch.Generator] = None):
        n_samples, n_features = X.shape
        self.centroids_ = torch.zeros((self.n_clusters, n_features), dtype=torch.float32, device=self.device)
        # track anchored (labeled-Frechet-mean) vs un-anchored clusters
        filled = torch.zeros(self.n_clusters, dtype=torch.bool, device=self.device)

        if y is not None:
            for k in range(self.n_clusters):
                mask = (y == k)
                if torch.any(mask):
                    X_cluster = X[mask]
                    self.centroids_[k] = self._frechet_mean(X_cluster, init=X_cluster[0])
                    filled[k] = True


        unfilled = torch.where(~filled)[0]
        if len(unfilled) > 0:
            if not filled.any():
                idx = torch.randint(0, n_samples, (1,), generator=generator).item()
                self.centroids_[unfilled[0]] = X[idx]
                filled[unfilled[0]] = True
                unfilled = unfilled[1:]

            for k in unfilled:
                existing = self.centroids_[filled]
                d2 = self.manifold.dist(X.unsqueeze(1), existing.unsqueeze(0)).pow(2).min(dim=1).values
                d2 = d2.detach().cpu()
                d2_sum = d2.sum()
                if d2_sum <= 0:
                    probs = torch.full((n_samples,), 1.0 / n_samples, device=self.device)
                else:
                    probs = d2 / d2_sum
                idx = torch.multinomial(probs, 1, generator=generator).item()
                self.centroids_[k] = X[idx]
                filled[k] = True

    def fit(self, X, y=None, generator: Optional[torch.Generator] = None):
        if y is not None:
            X, y = check_X_y(X, y, accept_sparse=False, dtype=[np.float32, np.float64])
        else:
            X = check_array(X, accept_sparse=False, dtype=[np.float32, np.float64])

        n_samples, n_features = X.shape
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_tensor = None if y is None else torch.tensor(y, dtype=torch.float32, device=self.device)

        self.init_centroids(X_tensor, y_tensor, generator=generator)

        with torch.no_grad():
            for epoch in range(self.max_iter):
                old_centroids = self.centroids_.clone()
                distances = self.distance(X_tensor, self.centroids_)
                labels = torch.argmin(distances, dim=1)

                if y is not None:
                    labeled_indices = (y_tensor != -1)
                    labels[labeled_indices] = y_tensor[labeled_indices].long()

                for k in range(self.n_clusters):
                    mask = (labels == k)
                    if torch.any(mask):
                        self.centroids_[k] = self._frechet_mean(X_tensor[mask], init=self.centroids_[k])

                self.centroids_ = self.manifold.projx(self.centroids_)
                center_shift = self.manifold.dist(self.centroids_, old_centroids).mean().item()
                # min_distances = torch.min(distances, dim=1)[0]
                # self.inertia_ = torch.sum(min_distances ** 2).item()
                assigned_distances = distances[torch.arange(n_samples), labels]
                self.inertia_ = torch.sum(assigned_distances ** 2).item()

                logger.debug(
                    f"[HyperbolicKMeans] Iter={epoch} | Shift={center_shift:.6f} | Inertia={self.inertia_:.4f}"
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
            self.kmeans = HyperbolicKMeans(n_clusters=n_clusters, **kwargs)
        elif space == Space.SPHERICAL:
            kwargs.pop("curvature", None)
            kwargs.pop("frechet_clip_norm", None)
            self.kmeans = SphericalKMeans(n_clusters=n_clusters, **kwargs)
        elif space == Space.EUCLIDEAN:
            kwargs.pop("curvature", None)
            kwargs.pop("frechet_clip_norm", None)
            self.kmeans = EuclideanKMeans(n_clusters=n_clusters, **kwargs)
        else:
            raise ValueError(f"Unsupported space: {space}")

    def fit(self, X, y=None, seed: Optional[int] = None):
        if self.space == Space.HYPERBOLIC:
            generator = None
            if seed is not None:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(seed)
            return self.kmeans.fit(X, y, generator=generator)
        else:
            rng = np.random.default_rng(seed) if seed is not None else None
            return self.kmeans.fit(X, y, rng=rng)

    def predict(self, X):
        return self.kmeans.predict(X)

    @property
    def centroids(self):
        return self.kmeans.cluster_centers_

    @property
    def labels_(self):
        return self.kmeans.labels_

    @property
    def inertia_(self):
        return self.kmeans.inertia_


class GeometricSemiSupKMeans:
    def __init__(self, k, space, curvature=0.05, max_iterations=100,
                 device="cpu", cluster_size=None, n_init: int = 1,
                 frechet_clip_norm: Optional[float] = None, **_ignored):
        self.k = k
        self.space = space
        self.curvature = curvature
        self.max_iterations = max_iterations
        self.device = device
        self.n_init = max(1, int(n_init))
        self.frechet_clip_norm = frechet_clip_norm

    def fit_mix(self, u_feats, l_feats, l_targets, seed: Optional[int] = None):
        u = u_feats.detach().cpu().numpy()
        l = l_feats.detach().cpu().numpy()
        lt = l_targets.detach().cpu().numpy().astype(np.int64)
        X = np.concatenate([l, u], axis=0)
        y = np.concatenate([lt, -np.ones(len(u), dtype=np.int64)])

        best_km, best_inertia = None, float("inf")
        for i in range(self.n_init):
            restart_seed = None if seed is None else seed + i
            kwargs = dict(
                space=self.space, n_clusters=self.k, curvature=self.curvature,
                max_iter=self.max_iterations, device=self.device,
            )
            if self.space == Space.HYPERBOLIC:
                kwargs["frechet_clip_norm"] = self.frechet_clip_norm
            km = GeometricKMeans(**kwargs)
            km.fit(X, y, seed=restart_seed)

            if km.inertia_ < best_inertia:
                best_inertia = km.inertia_
                best_km = km

        self._km = best_km
        self.labels_ = torch.as_tensor(self._km.labels_)
        self.cluster_centers_ = torch.as_tensor(self._km.centroids)
        self.inertia_ = best_inertia
        return self