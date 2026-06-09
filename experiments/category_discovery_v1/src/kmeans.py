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
    



class GeometricSemiSupKMeans:
    def __init__(self, k, space, curvature=0.05, max_iterations=100,
                 device="cpu", cluster_size=None, **_ignored):
        # _ignored swallows tolerance/init/n_init/random_state/n_jobs/
        # pairwise_batch_size/mode/protos so the reference call signature works
        self._km = GeometricKMeans(
            space=space, n_clusters=k, curvature=curvature,
            max_iter=max_iterations, device=device,
        )

    def fit_mix(self, u_feats, l_feats, l_targets):
        u = u_feats.detach().cpu().numpy()
        l = l_feats.detach().cpu().numpy()
        lt = l_targets.detach().cpu().numpy().astype(np.int64)
        X = np.concatenate([l, u], axis=0)
        y = np.concatenate([lt, -np.ones(len(u), dtype=np.int64)])  # -1 = unlabeled
        self._km.fit(X, y)
        # reference orders labels [labeled; unlabeled] — preserve that
        self.labels_ = torch.as_tensor(self._km.labels_)
        self.cluster_centers_ = torch.as_tensor(self._km.centroids)
        return self
    

if __name__ == "__main__":
    import sys
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    rng = np.random.default_rng(0)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def _make_blobs(k, d, n_per, sep=5.0, space=Space.EUCLIDEAN, c=0.05):
        """Create k well-separated gaussian blobs; returns feats, true labels."""
        feats, labels = [], []
        for cls in range(k):
            center = np.zeros(d, dtype=np.float32)
            center[cls % d] = sep * (cls + 1)
            pts = center + rng.standard_normal((n_per, d)).astype(np.float32) * 0.3
            feats.append(pts)
            labels.append(np.full(n_per, cls, dtype=np.int64))
        feats = np.concatenate(feats, axis=0)
        labels = np.concatenate(labels, axis=0)

        if space == Space.SPHERICAL:
            feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
        elif space == Space.HYPERBOLIC:
            # squash inside the Poincare ball of radius 1/sqrt(c)
            norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
            max_r = (1.0 / math.sqrt(c)) * 0.9
            feats = feats / norms * np.tanh(norms) * max_r
        return feats.astype(np.float32), labels

    import math
    from scipy.optimize import linear_sum_assignment

    def _cluster_acc(y_true, y_pred):
        D = max(y_pred.max(), y_true.max()) + 1
        w = np.zeros((D, D), dtype=np.int64)
        for t, p in zip(y_true, y_pred):
            w[p, t] += 1
        row, col = linear_sum_assignment(w.max() - w)
        mapping = {r: c for r, c in zip(row, col)}
        matched = np.array([mapping[p] for p in y_pred])
        return float(np.mean(matched == y_true))

    K, D, N_PER = 4, 8, 40

    # ---- TEST 1: basic fit_mix returns correct shapes & types ----
    logger.info("=" * 60)
    logger.info("TEST 1 — fit_mix output shapes and types (Euclidean)")
    logger.info("=" * 60)
    feats, labels = _make_blobs(K, D, N_PER, space=Space.EUCLIDEAN)
    n_l = (K * N_PER) // 2
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]

    l_feats = torch.tensor(feats[l_idx])
    u_feats = torch.tensor(feats[u_idx])
    l_targets = torch.tensor(labels[l_idx])

    km = GeometricSemiSupKMeans(k=K, space=Space.EUCLIDEAN, max_iterations=50, device=DEVICE)
    km.fit_mix(u_feats, l_feats, l_targets)

    n_total = len(l_idx) + len(u_idx)
    assert isinstance(km.labels_, torch.Tensor), "labels_ must be a torch.Tensor"
    assert isinstance(km.cluster_centers_, torch.Tensor), "cluster_centers_ must be a torch.Tensor"
    assert km.labels_.shape[0] == n_total, f"labels_ len {km.labels_.shape[0]} != {n_total}"
    assert km.cluster_centers_.shape[0] == K, f"got {km.cluster_centers_.shape[0]} centers, expected {K}"
    logger.info(f"  labels_={tuple(km.labels_.shape)} centers={tuple(km.cluster_centers_.shape)} — OK")

    # ---- TEST 2: label ordering is [labeled; unlabeled] ----
    logger.info("=" * 60)
    logger.info("TEST 2 — labeled rows come first and keep their targets")
    logger.info("=" * 60)
    labeled_part = km.labels_[: len(l_idx)].cpu().numpy()
    # semi-supervised: labeled samples must be assigned to their own target cluster
    assert np.array_equal(labeled_part, l_targets.cpu().numpy()), \
        "labeled rows were not pinned to their ground-truth clusters"
    logger.info("  labeled rows pinned to ground-truth clusters — OK")

    # ---- TEST 3: clustering recovers separated blobs (all spaces) ----
    logger.info("=" * 60)
    logger.info("TEST 3 — recovers well-separated blobs across spaces")
    logger.info("=" * 60)
    for space in [Space.EUCLIDEAN, Space.SPHERICAL, Space.HYPERBOLIC]:
        feats, labels = _make_blobs(K, D, N_PER, space=space)
        perm = rng.permutation(len(feats))
        l_idx, u_idx = perm[:n_l], perm[n_l:]
        l_feats = torch.tensor(feats[l_idx])
        u_feats = torch.tensor(feats[u_idx])
        l_targets = torch.tensor(labels[l_idx])

        km = GeometricSemiSupKMeans(
            k=K, space=space, curvature=0.05, max_iterations=100, device=DEVICE
        )
        km.fit_mix(u_feats, l_feats, l_targets)

        # build full true-label vector in [labeled; unlabeled] order
        y_true = np.concatenate([labels[l_idx], labels[u_idx]])
        acc = _cluster_acc(y_true, km.labels_.cpu().numpy())
        assert acc > 0.9, f"[{space.value}] cluster acc too low: {acc:.3f}"
        logger.info(f"  [{space.value}] cluster_acc={acc:.4f} — OK")

    # ---- TEST 4: ignored reference kwargs are accepted silently ----
    logger.info("=" * 60)
    logger.info("TEST 4 — reference call signature kwargs are swallowed")
    logger.info("=" * 60)
    km = GeometricSemiSupKMeans(
        k=K, space=Space.HYPERBOLIC, curvature=0.05, max_iterations=10,
        device=DEVICE, cluster_size=10, tolerance=1e-4, init="k-means++",
        n_init=10, random_state=0, n_jobs=1, pairwise_batch_size=128,
        mode=None, protos=None,
    )
    km.fit_mix(u_feats, l_feats, l_targets)
    logger.info("  extra kwargs accepted without error — OK")

    # ---- TEST 5: no labeled data (all unlabeled) still runs ----
    logger.info("=" * 60)
    logger.info("TEST 5 — degenerate case: tiny labeled set")
    logger.info("=" * 60)
    km = GeometricSemiSupKMeans(k=K, space=Space.EUCLIDEAN, max_iterations=20, device=DEVICE)
    km.fit_mix(u_feats, l_feats[:1], l_targets[:1])
    assert km.labels_.shape[0] == len(u_feats) + 1
    assert torch.isfinite(km.cluster_centers_).all(), "non-finite centers"
    logger.info("  single labeled sample handled — OK")

    logger.info("=" * 60)
    logger.info("ALL TESTS PASSED")
    logger.info("=" * 60)

    # ---- TEST 6: space-specific centroid geometry ----
    logger.info("=" * 60)
    logger.info("TEST 6 — centroids respect each space's geometric constraints")
    logger.info("=" * 60)

    # EUCLIDEAN: centroids are unconstrained arithmetic means (no norm constraint)
    feats, labels = _make_blobs(K, D, N_PER, space=Space.EUCLIDEAN)
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]
    km = GeometricSemiSupKMeans(k=K, space=Space.EUCLIDEAN, max_iterations=100, device=DEVICE)
    km.fit_mix(torch.tensor(feats[u_idx]), torch.tensor(feats[l_idx]), torch.tensor(labels[l_idx]))
    c = km.cluster_centers_.cpu().numpy()
    assert c.shape == (K, D)
    assert np.isfinite(c).all(), "euclidean centroids non-finite"
    # underlying impl uses EuclideanKMeans -> cosine/norm NOT enforced
    assert isinstance(km._km.kmeans, EuclideanKMeans)
    logger.info(f"  [euclidean] centers shape={c.shape}, finite, unconstrained norm — OK")

    # SPHERICAL: every centroid must lie on the unit sphere (||c|| == 1)
    feats, labels = _make_blobs(K, D, N_PER, space=Space.SPHERICAL)
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]
    km = GeometricSemiSupKMeans(k=K, space=Space.SPHERICAL, max_iterations=100, device=DEVICE)
    km.fit_mix(torch.tensor(feats[u_idx]), torch.tensor(feats[l_idx]), torch.tensor(labels[l_idx]))
    c = km.cluster_centers_.cpu().numpy()
    norms = np.linalg.norm(c, axis=1)
    assert isinstance(km._km.kmeans, SphericalKMeans)
    assert np.allclose(norms, 1.0, atol=1e-4), f"spherical centroids not unit-norm: {norms}"
    logger.info(f"  [spherical] all centroid norms ≈ 1.0 (max dev={np.abs(norms-1).max():.2e}) — OK")

    # HYPERBOLIC: every centroid must lie strictly inside the Poincare ball (||c|| < 1/sqrt(c))
    C_CURV = 0.05
    feats, labels = _make_blobs(K, D, N_PER, space=Space.HYPERBOLIC, c=C_CURV)
    perm = rng.permutation(len(feats))
    l_idx, u_idx = perm[:n_l], perm[n_l:]
    km = GeometricSemiSupKMeans(k=K, space=Space.HYPERBOLIC, curvature=C_CURV,
                                max_iterations=100, device=DEVICE)
    km.fit_mix(torch.tensor(feats[u_idx]), torch.tensor(feats[l_idx]), torch.tensor(labels[l_idx]))
    c = km.cluster_centers_.cpu().numpy()
    norms = np.linalg.norm(c, axis=1)
    boundary = 1.0 / math.sqrt(C_CURV)
    assert isinstance(km._km.kmeans, HyperbolicKMeans)
    assert np.isfinite(c).all(), "hyperbolic centroids non-finite"
    assert (norms < boundary).all(), \
        f"hyperbolic centroids escaped the ball: max||c||={norms.max():.4f} >= {boundary:.4f}"
    logger.info(f"  [hyperbolic] all centroids inside ball "
                f"(max||c||={norms.max():.4f} < {boundary:.4f}) — OK")

    # ---- TEST 7: curvature is forwarded only in hyperbolic space ----
    logger.info("=" * 60)
    logger.info("TEST 7 — curvature plumbed to hyperbolic, dropped elsewhere")
    logger.info("=" * 60)
    km_hyp = GeometricSemiSupKMeans(k=K, space=Space.HYPERBOLIC, curvature=0.2, device=DEVICE)
    assert abs(km_hyp._km.kmeans.curvature - 0.2) < 1e-9, "hyperbolic curvature not set"
    # spherical / euclidean impls don't carry a curvature attribute
    km_sph = GeometricSemiSupKMeans(k=K, space=Space.SPHERICAL, curvature=0.2, device=DEVICE)
    km_euc = GeometricSemiSupKMeans(k=K, space=Space.EUCLIDEAN, curvature=0.2, device=DEVICE)
    assert not hasattr(km_sph._km.kmeans, "curvature"), "spherical should not carry curvature"
    assert not hasattr(km_euc._km.kmeans, "curvature"), "euclidean should not carry curvature"
    logger.info("  curvature forwarded to hyperbolic only — OK")

    # ---- TEST 8: known centers — semi-sup recovers designed cluster locations ----
    logger.info("=" * 60)
    logger.info("TEST 8 — clusters land at known, hand-placed centers")
    logger.info("=" * 60)

    def _blobs_at(centers, n_per, jitter=0.25):
        """centers: (K,D) array of known locations. Returns feats, labels."""
        centers = np.asarray(centers, dtype=np.float32)
        K_, D_ = centers.shape
        feats, labels = [], []
        for cls in range(K_):
            pts = centers[cls] + rng.standard_normal((n_per, D_)).astype(np.float32) * jitter
            feats.append(pts)
            labels.append(np.full(n_per, cls, dtype=np.int64))
        return np.concatenate(feats), np.concatenate(labels), centers

    def _match_centers_to_truth(found, true_centers):
        """Hungarian-match found centroids to designed centers by distance."""
        cost = np.linalg.norm(found[:, None, :] - true_centers[None, :, :], axis=2)
        row, col = linear_sum_assignment(cost)
        # col[i] = which true center the found centroid row[i] maps to
        return {int(r): int(c) for r, c in zip(row, col)}, cost

    # Four well-separated, deliberately placed centers in 4-D
    KNOWN = np.array([
        [ 6.0,  0.0,  0.0,  0.0],   # class 0
        [ 0.0,  6.0,  0.0,  0.0],   # class 1
        [ 0.0,  0.0,  6.0,  0.0],   # class 2
        [ 0.0,  0.0,  0.0,  6.0],   # class 3
    ], dtype=np.float32)

    feats, labels, centers = _blobs_at(KNOWN, n_per=50)

    # Semi-sup setup: label ONLY classes 0 and 1; leave 2 and 3 fully unlabeled
    labeled_classes = {0, 1}
    is_labeled = np.array([lb in labeled_classes for lb in labels])
    # within labeled classes, only keep a third as labeled (rest go to unlabeled pool)
    keep = is_labeled & (rng.random(len(labels)) < 0.34)

    l_feats = torch.tensor(feats[keep])
    l_targets = torch.tensor(labels[keep])
    u_feats = torch.tensor(feats[~keep])

    km = GeometricSemiSupKMeans(k=4, space=Space.EUCLIDEAN, max_iterations=100, device=DEVICE)
    km.fit_mix(u_feats, l_feats, l_targets)
    found = km.cluster_centers_.cpu().numpy()

    mapping, cost = _match_centers_to_truth(found, centers)
    # every found centroid must sit very close to exactly one designed center
    max_match_dist = max(cost[r, c] for r, c in mapping.items())
    assert max_match_dist < 1.0, \
        f"a centroid landed far from every designed center: {max_match_dist:.3f}"

    # the two unlabeled classes (2, 3) must STILL be discovered at their known spots
    discovered_truths = set(mapping.values())
    assert {2, 3}.issubset(discovered_truths), \
        f"unlabeled classes not discovered; matched truths={discovered_truths}"

    # labeled classes must be pinned: their centroid ~ mean of their labeled points
    for cls in labeled_classes:
        # find which found centroid maps to this true class
        found_row = [r for r, c in mapping.items() if c == cls][0]
        expected = feats[labels == cls].mean(axis=0)
        dist = np.linalg.norm(found[found_row] - expected)
        assert dist < 0.6, f"labeled class {cls} centroid drifted: {dist:.3f}"

    logger.info(
        f"  all 4 centroids matched known centers (max dist={max_match_dist:.3f}); "
        f"unlabeled classes 2,3 discovered — OK"
    )