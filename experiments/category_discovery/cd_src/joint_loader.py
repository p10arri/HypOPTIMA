import os
import torch
from pathlib import Path
from typing import Optional, Union, Callable, Tuple
from loguru import logger

from torch.utils.data import DataLoader, ConcatDataset
from torchvision import transforms

from src.data.dataset_builder import NineClassesDatasetLoader
from experiments.category_discovery.cd_src.kermany_dataset_builder import KermanyDatasetLoader


class EvalDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx):
        item = self.dataset[idx]
        # Return ONLY the keys needed for evaluation
        # ensures both datasets look identical
        return {
            "img": item["img"],
            "label": item["label"],
            "idx": item["idx"]
        }
    
class CategoryDiscoveryJointLoader:
    """
    This loader builds TWO dataloaders:
      - labeled_loader   (NineClasses)
      - unlabeled_loader (Kermany)

    It also builds a JOINT loader that yields:
      {
        "labeled":   batch_from_nineclasses,
        "unlabeled": batch_from_kermany
      }

    The shorter loader is cycled so training can continue indefinitely.
    """

    def __init__(
        self,
        labeled_loader: NineClassesDatasetLoader,
        unlabeled_loader: KermanyDatasetLoader,
        drop_last: bool = True
    ):
        self.labeled_loader_builder = labeled_loader
        self.unlabeled_loader_builder = unlabeled_loader
        self.drop_last = drop_last

        self.labeled_train_loader = None
        self.labeled_val_loader = None

        self.unlabeled_train_loader = None
        self.unlabeled_val_loader = None

    def build_dataloaders(self):
        """
        Builds individual train/val loaders for labeled and unlabeled datasets.
        """
        labeled_train, labeled_val, _ = self.labeled_loader_builder.build_dataloaders()
        unlabeled_train, unlabeled_val, _ = self.unlabeled_loader_builder.build_dataloaders()

        self.labeled_train_loader = labeled_train
        self.labeled_val_loader = labeled_val

        self.unlabeled_train_loader = unlabeled_train
        self.unlabeled_val_loader = unlabeled_val

        return (
            self.labeled_train_loader,
            self.labeled_val_loader,
            self.unlabeled_train_loader,
            self.unlabeled_val_loader
        )

    def build_joint_train_loader(self):
        """
        Returns a generator-like iterable that yields joint batches:
            {"labeled": ..., "unlabeled": ...}
        """
        if self.labeled_train_loader is None or self.unlabeled_train_loader is None:
            self.build_dataloaders()

        return JointLoader(self.labeled_train_loader, self.unlabeled_train_loader)

    def build_joint_test_loader(self):
        if self.labeled_val_loader is None or self.unlabeled_val_loader is None:
            self.build_dataloaders()

        # Wrap them to standardize the dictionary keys
        ds_old = EvalDatasetWrapper(self.labeled_val_loader.dataset)
        ds_new = EvalDatasetWrapper(self.unlabeled_val_loader.dataset)

        joint_dataset = torch.utils.data.ConcatDataset([ds_old, ds_new])
        
        return torch.utils.data.DataLoader(
            joint_dataset,
            batch_size=self.unlabeled_loader_builder.batch_size,
            shuffle=False,
            num_workers=self.unlabeled_loader_builder.num_workers,
            pin_memory=self.unlabeled_loader_builder.pin_memory
        )

class JointLoader:
    """
    Cycles the shorter dataloader to match the longer one.
    """

    def __init__(self, labeled_loader: DataLoader, unlabeled_loader: DataLoader):
        self.labeled_loader = labeled_loader
        self.unlabeled_loader = unlabeled_loader

        self.labeled_len = len(labeled_loader)
        self.unlabeled_len = len(unlabeled_loader)

        self.max_len = max(self.labeled_len, self.unlabeled_len)

    def __len__(self):
        return self.max_len

    def __iter__(self):
        labeled_iter = iter(self.labeled_loader)
        unlabeled_iter = iter(self.unlabeled_loader)

        for _ in range(self.max_len):

            try:
                labeled_batch = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(self.labeled_loader)
                labeled_batch = next(labeled_iter)

            try:
                unlabeled_batch = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(self.unlabeled_loader)
                unlabeled_batch = next(unlabeled_iter)

            yield {
                "labeled": labeled_batch,
                "unlabeled": unlabeled_batch
            }



if __name__ == "__main__":
    logger.info("Testing CategoryDiscoveryDatasetLoader...")

    # Test augmentations
    train_aug = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224))
    ])

    test_aug = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224))
    ])

    labeled_loader = NineClassesDatasetLoader(
        batch_size=8,
        num_workers=2,
        pin_memory=True,
        train_transform=train_aug,
        test_transform=test_aug,
        drop_last=True
    )

    unlabeled_loader = KermanyDatasetLoader(
        batch_size=8,
        num_workers=2,
        pin_memory=True,
        train_transform=train_aug,
        test_transform=test_aug,
        drop_last=True
    )

    cd_loader = CategoryDiscoveryJointLoader(
        labeled_loader=labeled_loader,
        unlabeled_loader=unlabeled_loader
    )

    # Build joint loader
    joint_train_loader = cd_loader.build_joint_train_loader()

    logger.info(f"Joint loader length: {len(joint_train_loader)}")

    # Fetch one batch
    batch = next(iter(joint_train_loader))

    labeled_batch = batch["labeled"]
    unlabeled_batch = batch["unlabeled"]

    logger.info("=== LABELED BATCH (NineClasses) ===")
    logger.info(f"Keys: {list(labeled_batch.keys())}")
    logger.info(f"img shape: {labeled_batch['img'].shape}")
    logger.info(f"label shape: {labeled_batch['label'].shape}")
    logger.info(f"labels: {labeled_batch['label']}")
    logger.info(f"label_name sample: {labeled_batch['label_name']}")

    logger.info("=== UNLABELED BATCH (Kermany) ===")
    logger.info(f"Keys: {list(unlabeled_batch.keys())}")
    logger.info(f"img shape: {unlabeled_batch['img'].shape}")
    logger.info(f"label shape: {unlabeled_batch['label'].shape}")
    logger.info(f"labels: {unlabeled_batch['label']}")
    logger.info(f"label_name sample: {unlabeled_batch['label_name']}")

    # Quick sanity checks
    assert labeled_batch["img"].shape[0] == unlabeled_batch["img"].shape[0], \
        "Batch sizes differ between labeled and unlabeled loaders!"

    assert labeled_batch["img"].ndim == 4, "Expected labeled images to be [B,C,H,W]"
    assert unlabeled_batch["img"].ndim == 4, "Expected unlabeled images to be [B,C,H,W]"

    logger.info("✅ CategoryDiscoveryDatasetLoader sanity check passed.")