import os
import torch
from pathlib import Path
from typing import Optional, Union, Callable, Tuple, Dict
import numpy as np
from loguru import logger

from torch.utils.data import DataLoader, ConcatDataset, Subset
from torchvision import transforms

from src.data.dataset_builder import NineClassesDatasetLoader
from experiments.category_discovery.cd_src.kermany_dataset_builder import KermanyDatasetLoader
from src.utils.enums import UnifiedLabelMap


class AugmentationDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset, transform: Callable):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        # Transform the raw dictionary image
        if self.transform is not None:
            raw_img = item["img"]
            item["img"] = self.transform(raw_img)
            
        return item
    
class EvalDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx):
        item = self.dataset[idx]

        img = item["img"]
        # one view for evaluation
        if isinstance(img, (list, tuple)):
            img = img[0]

        return {
            "img": img,
            "label": item["label"],
            "idx": item["idx"]
        }
    
class KermanyLabelRemapper(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        target_label = UnifiedLabelMap.get_mapped_label(int(item["label"]))
        item["label"] = torch.tensor(target_label, dtype=torch.long)
        
        item["label_name"] = UnifiedLabelMap.get_label_name(target_label)
            
        return item


class UnifiedDatasetWrapper(torch.utils.data.Dataset):
    """
    Ensures both NineClasses and Kermany datasets expose an identical 
    dictionary, by unifying patient identifiers into a single key.
    """
    def __init__(self, dataset, default_label_name: str = "unknown"):
        self.dataset = dataset
        self.default_label_name = default_label_name

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        # Unify patient identification keys safely
        # 'PatientID' (Kermany), 'FileSetId' (NineClasses), or standard 'patient_id'
        patient_id = item.get("PatientID", item.get("FileSetId", item.get("patient_id", "unknown_patient")))
        
        label_name = item.get("label_name", item.get("label", self.default_label_name))
        
        return {
            "img": item["img"],
            "label": item["label"],
            "label_name": str(label_name).lower(),
            "patient_id": str(patient_id),
            "n_frames": int(item.get("n_frames", 1)),
            "idx": int(item.get("idx", idx))
        }
      
class OCTCategoryDiscoveryLoader:
    """
    Builds data loaders for OCT Category Discovery:
      - labeled_loader: Contains 50% of Kermany samples (excluding CNV entirely), with labels remapped to match with the NineClasses labels.
      - unlabeled_loader: ConcatDataset combining 100% of NineClasses and the remaining 
                          50% of Kermany (which includes ALL Kermany CNV samples).

    Pipeline Logic:
      Ingests unaugmented builders, executes the 50/50 partition split strictly 
      on the Kermany dataset, and dynamically injects target transforms downstream.                           
    """

    def __init__(
        self,
        nineclasses_builder: NineClassesDatasetLoader,
        kermany_builder: KermanyDatasetLoader,
        train_transform_labeled: Callable,    # Expected: normal (1 view)
        train_transform_unlabeled: Callable,  # Expected: heavy (2 views)
        test_transform: Callable,            
        seed: int = 42
    ):
        self.nineclasses_builder = nineclasses_builder
        self.kermany_builder = kermany_builder
        self.seed = seed

        self.train_transform_labeled = train_transform_labeled
        self.train_transform_unlabeled = train_transform_unlabeled
        self.test_transform = test_transform


        self.labeled_train_loader = None
        self.unlabeled_train_loader = None
        self.labeled_val_loader = None
        self.unlabeled_val_loader = None

    def _partition_kermany_dataset(self, kermany_train_dataset) -> Tuple[Subset, Subset]:
        """
        Splits Kermany dataset into 50% Labeled and 50% Unlabeled,
        forcing all CNV (label 9) samples into the Unlabeled split.
        """
        np.random.seed(self.seed)
        
        # Collect all labels 
        all_indices = np.arange(len(kermany_train_dataset))
        labels = np.array(kermany_train_dataset.get_labels())

        # Separate CNV (Label 9)
        cnv_mask = (labels == 9)
        cnv_indices = all_indices[cnv_mask]

        # Stratify each unique class 50/50 (except CNV)
        kermany_labeled_indices = []
        kermany_unlabeled_indices = [cnv_indices]
        
        unique_classes = np.unique(labels[~cnv_mask])
        for cls in unique_classes:
            cls_indices = all_indices[labels == cls]
            np.random.shuffle(cls_indices)
            
            half_point = len(cls_indices) // 2
            
            kermany_labeled_indices.append(cls_indices[:half_point])
            kermany_unlabeled_indices.append(cls_indices[half_point:])

        kermany_labeled_indices = np.concatenate(kermany_labeled_indices)
        kermany_unlabeled_indices = np.concatenate(kermany_unlabeled_indices)
        
        np.random.shuffle(kermany_labeled_indices)
        np.random.shuffle(kermany_unlabeled_indices)
        
        # logger.info(f"Kermany splits -> Labeled: {len(kermany_labeled_indices)} | Unlabeled (including CNV): {len(kermany_unlabeled_indices)}")
        
        labeled_subset = Subset(kermany_train_dataset, kermany_labeled_indices)
        unlabeled_subset = Subset(kermany_train_dataset, kermany_unlabeled_indices)
        
        return labeled_subset, unlabeled_subset

    def build_dataloaders(self):
        nc_train, nc_val, _ = self.nineclasses_builder.build_dataloaders()
        km_train, km_val, _ = self.kermany_builder.build_dataloaders()

        km_train_labeled_raw, km_train_unlabeled_raw = self._partition_kermany_dataset(km_train.dataset)

        km_labeled_remapped = UnifiedDatasetWrapper(KermanyLabelRemapper(km_train_labeled_raw))
        km_unlabeled_remapped = UnifiedDatasetWrapper(KermanyLabelRemapper(km_train_unlabeled_raw))
        nc_unlabeled_remapped = UnifiedDatasetWrapper(nc_train.dataset, default_label_name="nineclasses_unknown")

        # Inject augmentations
        # 1 view
        km_train_labeled_ds = AugmentationDatasetWrapper(km_labeled_remapped, self.train_transform_labeled)
        # 2 views
        km_train_unlabeled_ds = AugmentationDatasetWrapper(km_unlabeled_remapped, self.train_transform_unlabeled)
        nc_train_unlabeled_ds = AugmentationDatasetWrapper(nc_unlabeled_remapped, self.train_transform_unlabeled)

        # Build Joint Unlabeled Dataset: 100% NineClasses + 50% Kermany Residuals
        joint_unlabeled_train_ds = ConcatDataset([nc_train_unlabeled_ds, km_train_unlabeled_ds])

        self.labeled_train_loader = DataLoader(
            km_train_labeled_ds,
            batch_size=self.kermany_builder.batch_size,
            shuffle=True,
            num_workers=self.kermany_builder.num_workers,
            pin_memory=self.kermany_builder.pin_memory,
            drop_last=True
        )

        self.unlabeled_train_loader = DataLoader(
            joint_unlabeled_train_ds,
            batch_size=self.nineclasses_builder.batch_size,
            shuffle=True,
            num_workers=self.nineclasses_builder.num_workers,
            pin_memory=self.nineclasses_builder.pin_memory,
            drop_last=True
        )

        # Validation
        self.labeled_val_loader = DataLoader(
            AugmentationDatasetWrapper(UnifiedDatasetWrapper(KermanyLabelRemapper(km_val.dataset)), self.test_transform),
            batch_size=self.kermany_builder.batch_size,
            shuffle=False,
            num_workers=self.kermany_builder.num_workers,
            pin_memory=self.kermany_builder.pin_memory
        )

        self.unlabeled_val_loader = DataLoader(
            AugmentationDatasetWrapper(UnifiedDatasetWrapper(nc_val.dataset, default_label_name="nineclasses_unknown"), self.test_transform),
            batch_size=self.nineclasses_builder.batch_size,
            shuffle=False,
            num_workers=self.nineclasses_builder.num_workers,
            pin_memory=self.nineclasses_builder.pin_memory
        )

        return (
            self.labeled_train_loader,
            self.unlabeled_train_loader,
            self.labeled_val_loader,
            self.unlabeled_val_loader
        )

    def build_joint_train_loader(self):
        if self.labeled_train_loader is None or self.unlabeled_train_loader is None:
            self.build_dataloaders()
        return JointLoader(self.labeled_train_loader, self.unlabeled_train_loader)

    def build_joint_test_loader(self):
        if self.labeled_val_loader is None or self.unlabeled_val_loader is None:
            self.build_dataloaders()

        ds_labeled_val = EvalDatasetWrapper(self.labeled_val_loader.dataset)
        ds_unlabeled_val = EvalDatasetWrapper(self.unlabeled_val_loader.dataset)

        joint_dataset = ConcatDataset([ds_labeled_val, ds_unlabeled_val])
        
        return DataLoader(
            joint_dataset,
            batch_size=self.kermany_builder.batch_size,
            shuffle=False,
            num_workers=self.kermany_builder.num_workers,
            pin_memory=self.kermany_builder.pin_memory
        )

    
class JointLoader:
    def __init__(self, labeled_loader: DataLoader, unlabeled_loader: DataLoader):
        self.labeled_loader = labeled_loader
        self.unlabeled_loader = unlabeled_loader
        self.max_len = max(len(labeled_loader), len(unlabeled_loader))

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
    logger.info("Testing OCTCategoryDiscoveryLoader...")

    train_aug_mock = lambda x: x 
    test_aug_mock = lambda x: x

    nineclasses_loader = NineClassesDatasetLoader(
        batch_size=8, num_workers=2, pin_memory=True,
        train_transform=None, test_transform=None, drop_last=True
    )

    kermany_loader = KermanyDatasetLoader(
        batch_size=8, num_workers=2, pin_memory=True,
        train_transform=None, test_transform=None, drop_last=True
    )

    cd_loader = OCTCategoryDiscoveryLoader(
        nineclasses_builder=nineclasses_loader,
        kermany_builder=kermany_loader,
        train_transform_labeled=train_aug_mock,      # Normal (1 view) mock
        train_transform_unlabeled=train_aug_mock,    # Heavy (2 views) mock
        test_transform=test_aug_mock                 # Test mock
    )

    joint_train_loader = cd_loader.build_joint_train_loader()
    
    
    labeled_ds_len = len(cd_loader.labeled_train_loader.dataset)
    unlabeled_ds_len = len(cd_loader.unlabeled_train_loader.dataset)
    total_samples = labeled_ds_len + unlabeled_ds_len

    logger.info("=== DATASET METRICS ===")
    logger.info(f"Total Train Labeled Samples (50% Kermany Split): {labeled_ds_len}")
    logger.info(f"Total Train Unlabeled Samples (100% NineClasses + 50% Kermany Split): {unlabeled_ds_len}")
    logger.info(f"Total Train Combined Samples: {total_samples}")
    logger.info(f"Joint Loader Batch Length (Max Batches): {len(joint_train_loader)}")
    logger.info("=======================")

    # Sanity check batch
    batch = next(iter(joint_train_loader))
    logger.info("=== SANITY CHECK ===")
    logger.info(f"Labeled batch keys: {list(batch['labeled'].keys())}")
    logger.info(f"Target labels: {batch['labeled']['label']}")
    logger.info(f"Target label_name: {batch['labeled']['label_name']}")
