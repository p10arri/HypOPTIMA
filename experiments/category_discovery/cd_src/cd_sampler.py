from __future__ import annotations
 
import collections
import math
from typing import Any, Dict, Iterator, List, Optional, Sequence
 
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, Subset, WeightedRandomSampler
from loguru import logger

def _extract_labels(dataset: Dataset) -> np.ndarray:
    """
    Extract integer labels from a dataset, OCTCategoryDiscoveryLoader.
    """
    # Subset
    if isinstance(dataset, Subset):
        parent_labels = _extract_labels(dataset.dataset)
        return parent_labels[np.asarray(dataset.indices)]
 
    # get_labels()
    if hasattr(dataset, "get_labels"):
        try:
            return np.asarray(dataset.get_labels())
        except Exception:
            pass
 
    # .targets
    if hasattr(dataset, "targets"):
        try:
            return np.asarray(dataset.targets)
        except Exception:
            pass
 
    # .labels
    if hasattr(dataset, "labels"):
        try:
            return np.asarray(dataset.labels).reshape(-1)
        except Exception:
            pass
 
    # Recurse one level into a wrapper
    if hasattr(dataset, "dataset") and dataset.dataset is not dataset:
        try:
            return _extract_labels(dataset.dataset)
        except Exception:
            pass
 
    # Fallback: iterate.
    logger.warning(
        f"[cd_sampler] No label attribute found on {type(dataset).__name__}; "
        f"iterating dataset to extract labels. This is O(N) and may be slow."
    )
    labels: List[int] = []
    for i in range(len(dataset)):
        item = dataset[i]
        lbl = item["label"] if isinstance(item, dict) else item[1]
        labels.append(int(lbl.item()) if isinstance(lbl, torch.Tensor) else int(lbl))
    return np.asarray(labels, dtype=np.int64)
 
 
def _labels_to_indices(labels: np.ndarray) -> Dict[int, np.ndarray]:
    """Group sample positions by class. Returns {class: array_of_indices}."""
    bins: Dict[int, List[int]] = collections.defaultdict(list)
    for i, lbl in enumerate(labels):
        bins[int(lbl)].append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in bins.items()}


class CDWeightedRandomSampler(WeightedRandomSampler):
    """
    Inverse-frequency per-class oversampling for the labeled CD stream.
 
    weight_i = 1 / count(class_of_sample_i)
    """
 
    def __init__(
        self,
        dataset: Dataset,
        num_samples: Optional[int] = None,
        replacement: bool = True,
    ):
        labels = _extract_labels(dataset)
        classes, counts = np.unique(labels, return_counts=True)
        class_weight = {int(c): 1.0 / int(cnt) for c, cnt in zip(classes, counts)}
        sample_weights = np.asarray([class_weight[int(l)] for l in labels])
 
        logger.info(
            f"[CDWeightedRandomSampler] classes={classes.tolist()} "
            f"counts={counts.tolist()} "
            f"weights={[f'{class_weight[int(c)]:.5f}' for c in classes]}"
        )
 
        super().__init__(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=num_samples if num_samples is not None else len(labels),
            replacement=replacement,
        )


class CDAllClassesKSampler(Sampler):
    """
    Every batch contains all P classes with K images per class.
    Effective batch_size = len(all_classes) * k_per_class.
    Adaptation of sampler.AllClassesKSampler
    """
 
    def __init__(
        self,
        dataset: Dataset,
        k_per_class: int,
        batches_per_epoch: Optional[int] = None,
        seed: int = 0,
    ):
        super().__init__(None)
        if k_per_class < 1:
            raise ValueError(f"k_per_class must be >= 1, got {k_per_class}")
 
        labels = _extract_labels(dataset)
        self.labels_to_indices = _labels_to_indices(labels)
        self.all_classes = sorted(self.labels_to_indices.keys())
 
        if len(self.all_classes) == 0:
            raise ValueError("CDAllClassesKSampler: dataset contains no labels.")
 
        self.K = int(k_per_class)
        self.P = len(self.all_classes)
        self.batch_size = self.P * self.K
        self.seed = int(seed)
        self.epoch = 0
 
        if batches_per_epoch is None:
            self.batches_per_epoch = max(1, math.ceil(len(labels) / self.batch_size))
        else:
            if batches_per_epoch < 1:
                raise ValueError(
                    f"batches_per_epoch must be >= 1, got {batches_per_epoch}"
                )
            self.batches_per_epoch = int(batches_per_epoch)
 
        logger.info(
            f"[CDAllClassesKSampler] P={self.P} classes={self.all_classes} "
            f"K={self.K} batch_size={self.batch_size} "
            f"batches_per_epoch={self.batches_per_epoch}"
        )
 
    def set_epoch(self, epoch: int) -> None:
        """For deterministic reshuffling each epoch."""
        self.epoch = int(epoch)
 
    def __len__(self) -> int:
        return self.batches_per_epoch
 
    @staticmethod
    def _safe_choice(
        idxs: np.ndarray, size: int, rng: np.random.Generator
    ) -> List[int]:
        replace = len(idxs) < size
        return rng.choice(idxs, size=size, replace=replace).tolist()
 
    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        for _ in range(self.batches_per_epoch):
            batch: List[int] = []
            for cls in self.all_classes:
                batch.extend(
                    self._safe_choice(self.labels_to_indices[cls], self.K, rng)
                )
            rng.shuffle(batch)
            yield batch


if __name__ == "__main__":
    class _DummyDictDataset(Dataset):
        def __init__(self, labels):
            self.labels = np.asarray(labels)
 
        def __len__(self):
            return len(self.labels)
 
        def __getitem__(self, idx):
            return {
                "img": torch.zeros(3, 4, 4),
                "label": torch.tensor(int(self.labels[idx]), dtype=torch.long),
                "idx": idx,
            }
 
        def get_labels(self):
            return self.labels
 
    # 100 of class 0, 30 of class 1, 10 of class 2
    labels = np.array([0] * 100 + [1] * 30 + [2] * 10)
    ds = _DummyDictDataset(labels)
 
    print("\n--- CDWeightedRandomSampler ---")
    wsampler = CDWeightedRandomSampler(ds)
    drawn = list(iter(wsampler))
    drawn_labels = labels[drawn]
    classes, counts = np.unique(drawn_labels, return_counts=True)
    print(f"Drew {len(drawn)} samples; class hist: {dict(zip(classes.tolist(), counts.tolist()))}")
    # Each class should appear ~len(ds)/3 ≈ 47 times.
 
    print("\n--- CDAllClassesKSampler ---")
    bsampler = CDAllClassesKSampler(ds, k_per_class=8, seed=0)
    bsampler.set_epoch(0)
    batches = list(iter(bsampler))
    print(f"Batches per epoch: {len(batches)}")
    print(f"First batch size:  {len(batches[0])}  (expected P*K = 3*8 = 24)")
    first_batch_labels = labels[np.asarray(batches[0])]
    cls, cnt = np.unique(first_batch_labels, return_counts=True)
    print(f"First batch class hist: {dict(zip(cls.tolist(), cnt.tolist()))}")
    # Should be {0:8, 1:8, 2:8} for every batch.
 
    print("\n--- _extract_labels through Subset ---")
    sub = Subset(ds, indices=[0, 1, 2, 100, 101, 130])
    extracted = _extract_labels(sub)
    print(f"Subset labels: {extracted.tolist()} (expected [0,0,0,1,1,2])")
 
    print("\nSelf-tests OK.")
 