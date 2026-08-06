from __future__ import annotations

import os
import torch
from pathlib import Path
from typing import Optional, Union, Callable, Tuple, Dict, Literal
import numpy as np
from loguru import logger

from torch.utils.data import DataLoader, ConcatDataset, Subset, WeightedRandomSampler
from torchvision import transforms

from src.data.dataset_builder import NineClassesDatasetLoader
from experiments.category_discovery_v1.src.kermany_dataset_builder import KermanyDatasetLoader
from experiments.category_discovery_v1.src.cd_sampler import CDWeightedRandomSampler, CDAllClassesKSampler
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
            "idx": item["idx"],
            "source_split": item.get("source_split", "unknown")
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
            "idx": int(item.get("idx", idx)),
        }

class SourceTaggingDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset, source_tag: Literal["unlabeled", "labeled"]):
        self.dataset = dataset
        self.source_tag = source_tag

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        item["source_split"] = self.source_tag
        return item
    
class OCTCategoryDiscoveryLoader:
    """
    Builds data loaders for OCT Category Discovery:
       labeled_loader  : 50% stratified Kermany (DME, NORMAL, DRUSEN) with a
                      class-balanced WeightedRandomSampler so no class drowns.
        unlabeled_loader: 100% NineClasses + remaining 50% Kermany + all CNV.

    Pipeline Logic:
      Ingests unaugmented builders, executes the 50/50 partition split strictly 
      on the Kermany dataset, and dynamically injects target transforms downstream.                           
    """

    def __init__(
        self,
        nineclasses_builder: NineClassesDatasetLoader,
        kermany_builder: KermanyDatasetLoader,
        test_transform: Callable,
        train_transform_labeled: Optional[Callable] = None,    # Expected: normal (1 view)
        train_transform_unlabeled: Optional[Callable] = None,  # Expected: heavy (2 views)         
        seed: int = 42,
        labeled_sampler_kind: Literal["weighted", "p_k"] = "weighted",
        p_k_k_per_class: int = 8, 
    ):
        self.nineclasses_builder = nineclasses_builder
        self.kermany_builder = kermany_builder
        self.seed = seed

        self.train_transform_labeled = train_transform_labeled or test_transform
        self.train_transform_unlabeled = train_transform_unlabeled or test_transform
        self.test_transform = test_transform


        self.labeled_sampler_kind = labeled_sampler_kind
        self.p_k_k_per_class = int(p_k_k_per_class)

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

        # 50/50 kermany split with cnv all in unlabeled
        km_train_labeled_raw, km_train_unlabeled_raw = self._partition_kermany_dataset(km_train.dataset)
        km_val_labeled_raw, km_val_unlabeled_raw = self._partition_kermany_dataset(km_val.dataset)

        # Remap labels
        km_train_labeled_remap = UnifiedDatasetWrapper(KermanyLabelRemapper(km_train_labeled_raw))
        km_train_unlabeled_remap = UnifiedDatasetWrapper(KermanyLabelRemapper(km_train_unlabeled_raw))
        nc_train_unlabeled_remap = UnifiedDatasetWrapper(nc_train.dataset, default_label_name="nineclasses_unknown")

        km_val_labeled_remap = UnifiedDatasetWrapper(KermanyLabelRemapper(km_val_labeled_raw))
        km_val_unlabeled_remap = UnifiedDatasetWrapper(KermanyLabelRemapper(km_val_unlabeled_raw))
        nc_val_unlabeled_remap = UnifiedDatasetWrapper(nc_val.dataset, default_label_name="nineclasses_unknown")

        # Inject augmentations
        # 1 view
        km_train_labeled_ds = AugmentationDatasetWrapper(km_train_labeled_remap, self.train_transform_labeled)
        km_val_labeled_ds = AugmentationDatasetWrapper(km_val_labeled_remap, self.test_transform)
        # 2 views
        km_train_unlabeled_ds = AugmentationDatasetWrapper(km_train_unlabeled_remap, self.train_transform_unlabeled)
        km_val_unlabeled_ds = AugmentationDatasetWrapper(km_val_unlabeled_remap, self.test_transform)

        nc_train_unlabeled_ds = AugmentationDatasetWrapper(nc_train_unlabeled_remap, self.train_transform_unlabeled)
        nc_val_unlabeled_ds = AugmentationDatasetWrapper(nc_val_unlabeled_remap, self.test_transform)
        
        # Inject data source
        km_train_labeled_ds = SourceTaggingDataset(km_train_labeled_ds, "labeled")
        km_val_labeled_ds = SourceTaggingDataset(km_val_labeled_ds, "labeled")

        km_train_unlabeled_ds = SourceTaggingDataset(km_train_unlabeled_ds, "unlabeled")
        km_val_unlabeled_ds = SourceTaggingDataset(km_val_unlabeled_ds, "unlabeled")
        
        nc_train_unlabeled_ds = SourceTaggingDataset(nc_train_unlabeled_ds, "unlabeled")
        nc_val_unlabeled_ds = SourceTaggingDataset(nc_val_unlabeled_ds, "unlabeled")

        # Build Joint Unlabeled Dataset: 100% NineClasses + 50% Kermany Residuals
        joint_unlabeled_train_ds = ConcatDataset([nc_train_unlabeled_ds, km_train_unlabeled_ds])
        joint_unlabeled_val_ds = ConcatDataset([nc_val_unlabeled_ds, km_val_unlabeled_ds])

        # Apply sampler
        sampler_kind = self.labeled_sampler_kind
        logger.info(f"[OCTCategoryDiscoveryLoader] labeled sampler = {sampler_kind!r}")

        if sampler_kind == "weighted":
            self.labeled_train_loader = DataLoader(
                km_train_labeled_ds,
                batch_size=self.kermany_builder.batch_size,
                sampler=CDWeightedRandomSampler(km_train_labeled_ds),
                shuffle=False,
                num_workers=self.kermany_builder.num_workers,
                pin_memory=self.kermany_builder.pin_memory,
                drop_last=True,
            )
        elif sampler_kind == "p_k":
            self.labeled_train_loader = DataLoader(
                km_train_labeled_ds,
                batch_sampler=CDAllClassesKSampler(
                    km_train_labeled_ds,
                    k_per_class=self.p_k_k_per_class,
                    seed=self.seed,
                ),
                num_workers=self.kermany_builder.num_workers,
                pin_memory=self.kermany_builder.pin_memory,
            )
        
        else:
            raise ValueError(
                f"Unknown labeled_sampler_kind={sampler_kind!r}. "
                f"Expected 'weighted' or 'p_k'."
            )
        
        # Per-source sample balancing: Kermany ~57% larger than NineClasses
        nc_len = len(nc_train_unlabeled_ds)
        km_len = len(km_train_unlabeled_ds)
        weights = ([1.0 / nc_len] * nc_len) + ([1.0 / km_len] * km_len)
        unlabeled_sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(weights),
            num_samples=nc_len + km_len,
            replacement=True,
        )
        logger.info(
            f"[OCTCategoryDiscoveryLoader] unlabeled source balancing: "
            f"NineClasses={nc_len}, Kermany={km_len}, "
            f"expected batch ratio ≈ 50/50"
        )

        self.unlabeled_train_loader = DataLoader(
            joint_unlabeled_train_ds,
            batch_size=self.nineclasses_builder.batch_size,
            shuffle=False,
            sampler=unlabeled_sampler,
            num_workers=self.nineclasses_builder.num_workers,
            pin_memory=self.nineclasses_builder.pin_memory,
            drop_last=True
        )
        
        # Validation
        self.labeled_val_loader = DataLoader(
            km_val_labeled_ds,
            batch_size=self.kermany_builder.batch_size,
            shuffle=False, # sequential
            num_workers=self.kermany_builder.num_workers,
            pin_memory=self.kermany_builder.pin_memory
        )

        self.unlabeled_val_loader = DataLoader(
            joint_unlabeled_val_ds,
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

    def build_joint_val_loader(self):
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
    
    def build_joint_test_loader(self):
        _, _, nc_test = self.nineclasses_builder.build_dataloaders()
        _, _, km_test = self.kermany_builder.build_dataloaders()

        km_test_labeled_raw, km_test_unlabeled_raw = self._partition_kermany_dataset(km_test.dataset)

        km_test_labeled_remap = UnifiedDatasetWrapper(KermanyLabelRemapper(km_test_labeled_raw))
        km_test_unlabeled_remap = UnifiedDatasetWrapper(KermanyLabelRemapper(km_test_unlabeled_raw))
        nc_test_unlabeled_remap = UnifiedDatasetWrapper(nc_test.dataset, default_label_name="nineclasses_unknown")

        km_test_labeled_ds = AugmentationDatasetWrapper(km_test_labeled_remap, self.test_transform)
        km_test_unlabeled_ds = AugmentationDatasetWrapper(km_test_unlabeled_remap, self.test_transform)
        nc_test_unlabeled_ds = AugmentationDatasetWrapper(nc_test_unlabeled_remap, self.test_transform)

        km_test_labeled_ds = SourceTaggingDataset(km_test_labeled_ds, "labeled")
        km_test_unlabeled_ds = SourceTaggingDataset(km_test_unlabeled_ds, "unlabeled")
        nc_test_unlabeled_ds = SourceTaggingDataset(nc_test_unlabeled_ds, "unlabeled")

        joint_dataset = ConcatDataset([
            EvalDatasetWrapper(km_test_labeled_ds),
            EvalDatasetWrapper(km_test_unlabeled_ds),
            EvalDatasetWrapper(nc_test_unlabeled_ds),
        ])

        logger.info(
            f"[OCTCategoryDiscoveryLoader] True test set (never seen during training or checkpoint selection)"
            f"NineClasses(test)={len(nc_test.dataset)} "
            f"Kermany labeled={len(km_test_labeled_raw)} unlabeled={len(km_test_unlabeled_raw)} "
            f"total={len(joint_dataset)}"
        )

        return DataLoader(
            joint_dataset, batch_size=self.kermany_builder.batch_size, shuffle=False,
            num_workers=self.kermany_builder.num_workers, pin_memory=self.kermany_builder.pin_memory,
        )
    def build_joint_test_full_loader(self):
        #  joint eval set from the WHOLE of each source (train + val + test) 
 
        # Full datasets
        nc_train, nc_val, nc_test = self.nineclasses_builder.build_dataloaders()
        km_train, km_val, km_test = self.kermany_builder.build_dataloaders()
 
        # NineClasses
        nc_full = ConcatDataset([
            nc_train.dataset, nc_val.dataset, nc_test.dataset
        ])
 
        # Kermany partition per split
        km_lab_parts, km_unlab_parts = [], []
        for km_split in (km_train.dataset, km_val.dataset, km_test.dataset):
            lab_sub, unlab_sub = self._partition_kermany_dataset(km_split)
            km_lab_parts.append(lab_sub)
            km_unlab_parts.append(unlab_sub)
        km_labeled_raw = ConcatDataset(km_lab_parts)
        km_unlabeled_raw = ConcatDataset(km_unlab_parts)
 
        # Remap labels into the unified space
        km_labeled_remap = UnifiedDatasetWrapper(KermanyLabelRemapper(km_labeled_raw))
        km_unlabeled_remap = UnifiedDatasetWrapper(KermanyLabelRemapper(km_unlabeled_raw))
        nc_unlabeled_remap = UnifiedDatasetWrapper(nc_full, default_label_name="nineclasses_unknown")
 
        # Single eval view
        km_labeled_ds = AugmentationDatasetWrapper(km_labeled_remap, self.test_transform)
        km_unlabeled_ds = AugmentationDatasetWrapper(km_unlabeled_remap, self.test_transform)
        nc_unlabeled_ds = AugmentationDatasetWrapper(nc_unlabeled_remap, self.test_transform)

        km_labeled_ds = SourceTaggingDataset(km_labeled_ds, "labeled")
        km_unlabeled_ds = SourceTaggingDataset(km_unlabeled_ds, "unlabeled")
        nc_unlabeled_ds = SourceTaggingDataset(nc_unlabeled_ds, "unlabeled")
 
        # Concatenate
        ds_labeled = EvalDatasetWrapper(km_labeled_ds)
        ds_km_unlabeled = EvalDatasetWrapper(km_unlabeled_ds)
        ds_nc_unlabeled = EvalDatasetWrapper(nc_unlabeled_ds)
 
        joint_dataset = ConcatDataset([ds_labeled, ds_km_unlabeled, ds_nc_unlabeled])
 
        logger.info(
            f"[OCTCategoryDiscoveryLoader] FULL joint test set | "
            f"NineClasses(all)={len(nc_full)} "
            f"Kermany labeled={len(km_labeled_raw)} unlabeled={len(km_unlabeled_raw)} "
            f"total={len(joint_dataset)}"
        )
 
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

    def __len__(self):
        return len(self.unlabeled_loader)

    def __iter__(self):
        labeled_iter = iter(self.labeled_loader)
        unlabeled_iter = iter(self.unlabeled_loader)

        for unlabeled_batch in unlabeled_iter:
            try:
                labeled_batch = next(labeled_iter)
            except StopIteration:
                labeled_iter  = iter(self.labeled_loader)
                labeled_batch = next(labeled_iter) # Refill labeled iterator if exhausted (it's much shorter).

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
        batch_size=20, num_workers=2, pin_memory=True,
        train_transform=None, test_transform=None, drop_last=True
    )

    kermany_loader = KermanyDatasetLoader(
        batch_size=20, num_workers=2, pin_memory=True,
        train_transform=None, test_transform=None, drop_last=True
    )

    cd_loader = OCTCategoryDiscoveryLoader(
        nineclasses_builder=nineclasses_loader,
        kermany_builder=kermany_loader,
        train_transform_labeled=train_aug_mock,      
        train_transform_unlabeled=train_aug_mock,    
        test_transform=test_aug_mock                 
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

    # Unique labels for Labeled dataset
    labeled_ds = cd_loader.labeled_train_loader.dataset
    unique_labeled_ids = set()
    unique_labeled_names = set()
    for i in range(len(labeled_ds)):
        item = labeled_ds[i]
        lbl_id = int(item["label"].item()) if isinstance(item["label"], torch.Tensor) else int(item["label"])
        unique_labeled_ids.add(lbl_id)
        unique_labeled_names.add(item["label_name"])
        
    # Unique labels for Unlabeled dataset
    unlabeled_ds = cd_loader.unlabeled_train_loader.dataset
    unique_unlabeled_ids = set()
    unique_unlabeled_names = set()
    for i in range(len(unlabeled_ds)):
        item = unlabeled_ds[i]
        lbl_id = int(item["label"].item()) if isinstance(item["label"], torch.Tensor) else int(item["label"])
        unique_unlabeled_ids.add(lbl_id)
        unique_unlabeled_names.add(item["label_name"])

    logger.info(f"Unique LABELED IDs:   {sorted(list(unique_labeled_ids))}")
    logger.info(f"Unique LABELED Names: {sorted(list(unique_labeled_names))}")
    logger.info(f"Unique UNLABELED IDs:   {sorted(list(unique_unlabeled_ids))}")
    logger.info(f"Unique UNLABELED Names: {sorted(list(unique_unlabeled_names))}")

    # === FIXED MAIN: Display source tagging metrics in sanity check ===
    batch = next(iter(joint_train_loader))
    logger.info("=== SANITY CHECK ===")
    logger.info(f"Labeled batch keys: {list(batch['labeled'].keys())}")
    logger.info(f"Target labels: {batch['labeled']['label']}")
    logger.info(f"Target label_name: {batch['labeled']['label_name']}")
    logger.info(f"Labeled source tags sample: {batch['labeled']['source_split'][:4]}")  # Logs list elements
    logger.info(f"Unlabeled batch keys: {list(batch['unlabeled'].keys())}")
    logger.info(f"Unlabeled target labels: {batch['unlabeled']['label']}")
    logger.info(f"Unlabeled target label_name: {batch['unlabeled']['label_name']}")
    logger.info(f"Unlabeled source tags sample: {batch['unlabeled']['source_split'][:4]}")

    ## Evaluation loader
    logger.info("============================================")
    logger.info("=== CALCULATING UNIQUE EVALUATION LABELS ===")
    
    labeled_val_ds = cd_loader.labeled_val_loader.dataset
    unique_val_labeled_ids = set()
    unique_val_labeled_names = set()
    for i in range(len(labeled_val_ds)):
        item = labeled_val_ds[i]
        lbl_id = int(item["label"].item()) if isinstance(item["label"], torch.Tensor) else int(item["label"])
        unique_val_labeled_ids.add(lbl_id)
        unique_val_labeled_names.add(item["label_name"])
        
    unlabeled_val_ds = cd_loader.unlabeled_val_loader.dataset
    unique_val_unlabeled_ids = set()
    unique_val_unlabeled_names = set()
    for i in range(len(unlabeled_val_ds)):
        item = unlabeled_val_ds[i]
        lbl_id = int(item["label"].item()) if isinstance(item["label"], torch.Tensor) else int(item["label"])
        unique_val_unlabeled_ids.add(lbl_id)
        unique_val_unlabeled_names.add(item["label_name"])

    logger.info(f"Unique VAL LABELED IDs:     {sorted(list(unique_val_labeled_ids))}")
    logger.info(f"Unique VAL LABELED Names:   {sorted(list(unique_val_labeled_names))}")
    logger.info(f"Unique VAL UNLABELED IDs:   {sorted(list(unique_val_unlabeled_ids))}")
    logger.info(f"Unique VAL UNLABELED Names: {sorted(list(unique_val_unlabeled_names))}")
    logger.info("============================================")
    
    # === FIXED MAIN: Validate tags tracking correctly across Concat Evaluation Dataset ===
    joint_test_loader = cd_loader.build_joint_test_loader()
    test_batch = next(iter(joint_test_loader))
    logger.info("=== SANITY CHECK: JOINT TEST FULL BATCH ===")
    logger.info(f"Test batch keys: {list(test_batch.keys())}")
    logger.info(f"Test batch labels: {test_batch['label']}")
    logger.info(f"Test batch source splits track: {test_batch['source_split']}")
    logger.info("======================================")

    # === Validate tags tracking correctly across Concat Evaluation Dataset ===
    joint_test_loader_full = cd_loader.build_joint_test_full_loader()
    test_batch = next(iter(joint_test_loader_full))
    logger.info("=== SANITY CHECK: JOINT TEST FULL BATCH ===")
    logger.info(f"Test batch keys: {list(test_batch.keys())}")
    logger.info(f"Test batch labels: {test_batch['label']}")
    logger.info(f"Test batch source splits track: {test_batch['source_split']}")
    logger.info("======================================")