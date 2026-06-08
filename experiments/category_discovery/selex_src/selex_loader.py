from __future__ import annotations
from typing import List, Tuple

import torch
from torch.utils.data import (
    Dataset, DataLoader, ConcatDataset, WeightedRandomSampler,
)
from loguru import logger


class HypSelExMergedItem(Dataset):
    """
    Wraps one source dataset, attaching a stable global offset to idx and a
    fixed mask_lab flag. Guarantees images come out as a 2-element list (two
    contrastive views); if the underlying transform produced a single view it
    is duplicated so the contrastive loss still has two views.
    """

    def __init__(self, dataset: Dataset, is_labeled: bool, index_offset: int):
        self.dataset = dataset
        self.is_labeled = bool(is_labeled)
        self.offset = int(index_offset)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        img = item["img"]
        if isinstance(img, (list, tuple)):
            views = list(img[:2]) if len(img) >= 2 else [img[0], img[0]]
        else:
            views = [img, img]
        label = item["label"]
        if not torch.is_tensor(label):
            label = torch.tensor(int(label), dtype=torch.long)
        uq_idx = self.offset + idx
        return views, label, uq_idx, self.is_labeled


def hypselex_collate(batch) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate into the reference tuple:
        images   : [view1_tensor[B,C,H,W], view2_tensor[B,C,H,W]]
        labels   : [B]
        uq_idxs  : [B]
        mask_lab : [B] bool  (reference passes mask_lab[:,0]; here it's already 1-D)
    """
    views0 = torch.stack([b[0][0] for b in batch], dim=0)
    views1 = torch.stack([b[0][1] for b in batch], dim=0)
    labels = torch.stack([b[1] for b in batch], dim=0)
    uq = torch.tensor([b[2] for b in batch], dtype=torch.long)
    mask = torch.tensor([b[3] for b in batch], dtype=torch.bool)
    return [views0, views1], labels, uq, mask


class HypSelExLoaderFactory:
    """
    Builds the HypSelEx merged train loader + a no-shuffle merged loader for
    prototype extraction, reusing the datasets already assembled by an
    OCTCategoryDiscoveryLoader instance.
    """

    def __init__(self, cd_loader, batch_size: int, num_workers: int, pin_memory: bool):
        # ensure underlying datasets are built
        if cd_loader.labeled_train_loader is None or cd_loader.unlabeled_train_loader is None:
            cd_loader.build_dataloaders()
        self.cd_loader = cd_loader
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        lab_ds = cd_loader.labeled_train_loader.dataset
        unlab_ds = cd_loader.unlabeled_train_loader.dataset
        self.label_len = len(lab_ds)
        self.unlabeled_len = len(unlab_ds)

        # stable global offsets: labeled occupy [0, label_len),
        # unlabeled occupy [label_len, label_len + unlabeled_len)
        self.merged = ConcatDataset([
            HypSelExMergedItem(lab_ds, is_labeled=True, index_offset=0),
            HypSelExMergedItem(unlab_ds, is_labeled=False, index_offset=self.label_len),
        ])
        logger.info(
            f"[HypSelExLoaderFactory] merged dataset: labeled={self.label_len} "
            f"unlabeled={self.unlabeled_len} total={len(self.merged)}"
        )

    def _balanced_sampler(self) -> WeightedRandomSampler:
        total = self.label_len + self.unlabeled_len
        # reference: 1 for labeled, label_len/total for unlabeled
        w = (
            [1.0] * self.label_len
            + [self.label_len / total] * self.unlabeled_len
        )
        return WeightedRandomSampler(
            torch.DoubleTensor(w), num_samples=total, replacement=True
        )

    def build_train_loader(self) -> DataLoader:
        return DataLoader(
            self.merged,
            batch_size=self.batch_size,
            sampler=self._balanced_sampler(),
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=hypselex_collate,
            drop_last=True,
        )

    def build_proto_loader(self) -> DataLoader:
        # sequential, every sample exactly once for prototype fit
        return DataLoader(
            self.merged,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=hypselex_collate,
            drop_last=False,
        )