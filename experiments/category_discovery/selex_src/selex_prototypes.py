from __future__ import annotations

# ADD ──────────────────────────────────────────────────────────────────────
# HypSelEx hierarchical prototype extractor + confusion-factor builder.
#
# Faithful adaptation of:
#   extract_labeled_protos()  -> train_HypSelEx.py L~430
#   the in-loop confusion_factor construction (cluster radius / distance / pair)
#
# Two responsibilities:
#   1) PrototypeBank.extract(): every prototype_extraction_interval epochs,
#      run hierarchical semi-supervised KMeans over the merged loader to build
#      per-level prototypes + per-sample cluster assignments, keyed by the
#      stable unique index (uq_idx) so they can be looked up per training batch.
#   2) build_confusion_factor(): per training batch, turn the cached prototypes
#      + radii into the [2B, 2B] soft confusion matrix consumed by HypSelExLoss.
#
# SemiSupKMeans dependency: the reference imports
#   methods.clustering.faster_mix_k_means_pytorch.K_Means as SemiSupKMeans
# This module takes that class as an injected dependency so you can plug in the
# HypCD implementation (or your GeometricKMeans semi-sup variant) without this
# file hard-importing a path that may not exist in your tree.
# ───────────────────────────────────────────────────────────────────────────

import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from src.utils.enums import Space


class HypSelExPrototypeBank:
    def __init__(
        self,
        semisup_kmeans_cls: Callable,   # e.g. faster_mix K_Means
        num_labeled_classes: int,
        num_unlabeled_classes: int,
        device: torch.device,
        distance: str = "euclidean",    # "euclidean" | "cosine"
        cluster_momentum: float = 1.0,
        strategy: str = "zero_one",     # "zero_one" | "pair_dist" | "pair_cluster"
        unbalanced: bool = False,
    ):
        self.KMeans = semisup_kmeans_cls
        self.n_labeled = int(num_labeled_classes)
        self.n_unlabeled = int(num_unlabeled_classes)
        self.device = device
        self.distance = distance
        self.cluster_momentum = float(cluster_momentum)
        self.strategy = strategy
        self.unbalanced = unbalanced

        # cached after each extract()
        self.uq_index: Optional[np.ndarray] = None          # sorted lookup keys
        self.preds_ind_list: List[torch.Tensor] = []        # per-level [N] labels
        self.cluster_protos_list: List[torch.Tensor] = []   # per-level [K_i, D]
        self.cluster_radius_list: List[torch.Tensor] = []   # per-level [K_i]

    # ── prototype extraction (reference extract_labeled_protos) ────────────
    @torch.no_grad()
    def extract(self, model: torch.nn.Module, merge_loader) -> Dict[str, float]:
        model.eval()
        all_feats, targets, mask, ids = [], [], [], []

        for batch in merge_loader:
            images, label, uq_idx, mask_lab = self._unpack(batch)
            images = images.to(self.device)
            out = model(images)
            feats = out["features"] if isinstance(out, dict) else out
            all_feats.append(F.normalize(feats, dim=-1).cpu().numpy())
            targets.append(label.cpu().numpy())
            ids.append(uq_idx.cpu().numpy())
            mask.append(mask_lab.cpu().bool().numpy())

        all_feats = np.concatenate(all_feats)
        targets = np.concatenate(targets)
        ids = np.concatenate(ids)
        mask = np.concatenate(mask).astype(bool)

        self.uq_index = ids
        l_feats, u_feats = all_feats[mask], all_feats[~mask]
        l_targets = targets[mask]
        n_samples = len(targets)

        cluster_size = None if self.unbalanced else math.ceil(
            n_samples / (self.n_labeled + self.n_unlabeled)
        )
        km = self.KMeans(
            k=self.n_labeled + self.n_unlabeled, tolerance=1e-4,
            max_iterations=10, init="k-means++", n_init=1,
            random_state=None, n_jobs=None, pairwise_batch_size=1024,
            mode=None, protos=None, cluster_size=cluster_size,
        )
        lf, uf, lt = (
            torch.from_numpy(x).to(self.device)
            for x in (l_feats, u_feats, l_targets)
        )
        km.fit_mix(uf, lf, lt)

        all_preds = km.labels_
        protos = km.cluster_centers_

        self.preds_ind_list = [all_preds.clone()]
        self.cluster_protos_list = [protos.clone()]

        # hierarchical halving (reference "Hierarchy clustering" block)
        from sklearn.cluster import KMeans as SkKMeans
        label_proto = protos.cpu().numpy()[: self.n_labeled, :]
        mask_known = (all_preds < self.n_labeled).cpu().numpy()
        lf_h = torch.from_numpy(all_feats[mask_known]).to(self.device)
        uf_h = torch.from_numpy(all_feats[~mask_known]).to(self.device)

        n_lab, n_nov = self.n_labeled, self.n_unlabeled
        while n_lab > 1:
            n_lab = max(int(n_lab / 2), 1)
            n_nov = max(int(n_nov / 2), 1)
            km_l = SkKMeans(n_clusters=n_lab, random_state=0).fit(label_proto)
            preds_labels = torch.from_numpy(km_l.labels_).to(self.device)
            level_l_targets = preds_labels[all_preds[mask_known]]
            csize = None if self.unbalanced else math.ceil(
                n_samples / (n_lab + n_nov)
            )
            km_h = self.KMeans(
                k=n_lab + n_nov, tolerance=1e-4, max_iterations=10,
                init="k-means++", n_init=1, random_state=None, n_jobs=None,
                pairwise_batch_size=1024, mode=None, protos=None,
                cluster_size=csize,
            )
            km_h.fit_mix(uf_h, lf_h, level_l_targets)
            self.preds_ind_list.append(km_h.labels_.to(self.device).clone())
            self.cluster_protos_list.append(km_h.cluster_centers_.clone())

        # post-process protos (cosine -> normalize) and init radii
        self.cluster_radius_list = []
        for i in range(len(self.preds_ind_list)):
            self.preds_ind_list[i] = self.preds_ind_list[i].to(self.device).long()
            p = self.cluster_protos_list[i].to(self.device)
            if self.distance == "cosine":
                p = p / (torch.norm(p, dim=1, keepdim=True) + 1e-9)
            self.cluster_protos_list[i] = p

            if self.distance == "euclidean":
                cd = torch.cdist(p, p)
            else:
                cd = torch.matmul(p, p.T)
            eye = torch.eye(cd.shape[0], device=self.device) * cd.max()
            radius = (cd + eye).min(dim=1)[0] / 2.0
            self.cluster_radius_list.append(radius.clone())

        logger.info(
            f"[HypSelExPrototypeBank] extracted {len(self.preds_ind_list)} "
            f"hierarchy levels | N={n_samples}"
        )
        # metrics dict left to the caller's evaluator; return empty placeholder
        return {}

    # ── per-batch confusion factor (reference in-loop block) ───────────────
    @torch.no_grad()
    def build_confusion_factor(
        self,
        all_features: torch.Tensor,   # [2B, D] detached Euclidean backbone feats
        uq_idxs: torch.Tensor,        # [B] stable unique indices for this batch
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        device = all_features.device
        order = np.argsort(self.uq_index)

        if self.distance == "euclidean":
            pair_dist = torch.cdist(all_features, all_features)
        else:
            nf = all_features / (torch.norm(all_features, dim=1, keepdim=True) + 1e-9)
            pair_dist = torch.matmul(nf, nf.T)

        confusion = torch.zeros_like(pair_dist)
        n_lab, n_unlab = self.n_labeled, self.n_unlabeled
        batch_proto_labels: List[torch.Tensor] = []

        uq_np = uq_idxs.cpu().numpy()
        for i in range(len(self.preds_ind_list)):
            cluster_labels = self.preds_ind_list[i][order[uq_np]].clone()
            indexer = F.one_hot(
                cluster_labels.long(), n_lab + n_unlab
            ).float().T
            n_lab = max(int(n_lab / 2), 1)
            n_unlab = max(int(n_unlab / 2), 1)

            indexer = torch.cat([indexer, indexer], dim=1)  # both views
            n_per = torch.sum(indexer, dim=1, keepdim=True)
            n_per[n_per == 0] = 1

            protos = self.cluster_protos_list[i].float()
            if self.distance == "euclidean":
                dist = torch.cdist(all_features, protos)
            else:
                nf = all_features / (torch.norm(all_features, dim=1, keepdim=True) + 1e-9)
                dist = torch.matmul(nf, protos.T)

            self.cluster_radius_list[i] = (
                (indexer * dist.T).sum(dim=1) / n_per.squeeze()
            ) * (1 - self.cluster_momentum) + (
                self.cluster_radius_list[i] * self.cluster_momentum
            )

            cl2 = torch.cat([cluster_labels, cluster_labels])  # [2B] for confusion
            # ADD ── SupCon consumes single-copy labels [B]; only the confusion
            #        matrix below uses the doubled cl2. Returning cl2 here is the
            #        bug that mismatched the [B,2,D] semisup SupCon mask.
            batch_proto_labels.append(cluster_labels.clone())  # [B]

            if self.distance == "euclidean":
                if self.strategy == "zero_one":
                    confusion += (
                        pair_dist > 2 * self.cluster_radius_list[i][cl2]
                    ).float() / 2 ** i
                elif self.strategy == "pair_dist":
                    confusion += pair_dist / 2 ** i
                elif self.strategy == "pair_cluster":
                    confusion += dist[:, cl2] / 2 ** i
            else:
                if self.strategy == "zero_one":
                    confusion += (
                        pair_dist < dist[:, cl2] / 2
                    ).float() / 2 ** i
                elif self.strategy == "pair_dist":
                    confusion += -pair_dist / 2 ** i
                elif self.strategy == "pair_cluster":
                    confusion += -dist[:, cl2] / 2 ** i

        return confusion, batch_proto_labels

    # ── batch unpacking helper ─────────────────────────────────────────────
    @staticmethod
    def _unpack(batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Accepts either the HypSelEx merged-loader tuple
            (images, labels, uq_idxs, mask_lab)
        or a dict from this repo's wrappers. images may be a list (views);
        prototype extraction uses a single view.
        """
        if isinstance(batch, (list, tuple)) and not isinstance(batch[0], dict):
            images, label, uq_idx, mask_lab = batch
            if isinstance(images, (list, tuple)):
                images = images[0]
            return images, label, uq_idx, mask_lab.bool()
        # dict fallback
        img = batch["img"]
        if isinstance(img, (list, tuple)):
            img = img[0]
        label = batch["label"]
        uq_idx = batch.get("idx", torch.arange(len(label)))
        src = batch.get("source_split", ["unlabeled"] * len(label))
        mask_lab = torch.tensor(
            [str(s).lower() == "labeled" for s in src], dtype=torch.bool
        )
        return img, label, uq_idx, mask_lab