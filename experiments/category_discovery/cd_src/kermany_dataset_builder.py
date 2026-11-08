import os
import csv
import torch
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, List, Union, Optional, Callable
from abc import ABC, abstractmethod

from loguru import logger
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from copy import deepcopy

from src.utils.enums import DatasetSplit, KermanyLabel

# --------------------------------------------------
# PATHS
# --------------------------------------------------
PROJ_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DATA_DIR = PROJ_ROOT / "OPTIMA" / "processed"
KERMANY_DATA_DIR = Path("/optima/exchange/taha/kermany")

KERMANY_CLASS_MAP = {
    "CNV": KermanyLabel.CNV.value,
    "DME": KermanyLabel.DME.value,
    "DRUSEN": KermanyLabel.DRUSEN.value,
    "NORMAL": KermanyLabel.NORMAL.value,
}

def RemoveRegistrationArtifactsPIL(img: Image.Image, threshold: int = 254, dilation_kernel_size: int = 7, dilation_iterations: int = 2) -> Image.Image:
    if not isinstance(img, Image.Image):
        raise ValueError(f"RemoveRegistrationArtifactsPIL expects a PIL.Image but got {type(img)}")

    mode = img.mode
    arr = np.array(img)  # usually uint8

    # Normalize arr to uint8 if it's not
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    # Handle different modes
    if arr.ndim == 2:  # grayscale 'L'
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 3:  # 'RGB'
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(f"Unsupported image shape {arr.shape} for mode {mode}")

    # threshold to find white regions
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # find contours (compat across OpenCV versions)
    contours_res = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours_res[0] if len(contours_res) == 2 else contours_res[1]

    if not contours:
        return img
    # select contours touching any image border
    border_contours = []
    for c in contours:
        x, y, h, w = cv2.boundingRect(c)
        if (x == 0 and y == 0) or (x + w == mask.shape[1] and y==0) or (x + w == mask.shape[1] and y + h == mask.shape[0]) or (x==0 and y + h == mask.shape[0]):
            border_contours.append(c)

    if not border_contours:
        return img

    largest_mask = np.zeros_like(mask)
    for c in border_contours:
        cv2.drawContours(largest_mask, [c], -1, 255, thickness=cv2.FILLED)

    kernel = np.ones((dilation_kernel_size, dilation_kernel_size), dtype=np.uint8)
    largest_mask_dilated = cv2.dilate(largest_mask, kernel, iterations=dilation_iterations)

    # invert: content_mask == areas to keep
    content_mask = cv2.bitwise_not(largest_mask_dilated)

    # apply mask
    result_u8 = cv2.bitwise_and(arr, arr, mask=content_mask)
    # convert back to PIL with the original mode
    result_img = Image.fromarray(result_u8, mode=mode)
    return result_img

class DatasetSaver(ABC):
    def __init__(self):
        self.dataset_name = self._get_dataset_name()
        self.transforms_npz = self._get_transform()
        self.output_columns = self._get_output_columns()

    @abstractmethod
    def _get_output_columns(self) -> List[str]: pass

    def _make_new_csv_file(self, name: Path):
        with open(f"{name}.csv", mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(self.output_columns)

    def _append_to_csv_file(self, name: Path, row: dict):
        with open(f"{name}.csv", mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([row.get(col, "") for col in self.output_columns])

    def save_dataset(self, limit_per_split: Optional[int] = None):
        data_splits = self._load_raw_data()

        for split_enum, df in zip(DatasetSplit, data_splits):
            # Select middle slices (handles the "volume" to 2D logic)
            df = self._select_middle_slices(df)

            # If testing, take a small subset
            if limit_per_split is not None:
                df = df.sample(min(limit_per_split, len(df)), random_state=42).reset_index(drop=True)

            save_path = self._get_save_path() / split_enum.value
            os.makedirs(save_path, exist_ok=True)

            csv_name = self._get_save_path() / split_enum.value
            self._make_new_csv_file(csv_name)

            logger.info(f"Processing {split_enum.name} | size={len(df)}")

            for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df))):
                img = self._get_image(row["FullPath"])
                img = self.transforms_npz(img)

                img_name = save_path / f"img_{i+1}.npz"
                label_int = KERMANY_CLASS_MAP[row["Class"]]

                row_out = {
                    "img": str(img_name),
                    "PatientID": row["PatientID"],
                    "label": row["Class"],
                    "label_int": label_int,
                    "n_frames": row["Bscan"],
                }

                self._append_to_csv_file(csv_name, row_out)
                np.savez(img_name, img=img)

    def _select_middle_slices(self, df: pd.DataFrame) -> pd.DataFrame:
        selected = []
        grouped = df.groupby(["Class", "PatientID"])
        for (_, _), group in grouped:
            group = group.sort_values("Filename").reset_index(drop=True)
            # Use Bscan as frame count or use actual list length
            n_frames = len(group)
            mid_idx = n_frames // 2
            selected.append(group.iloc[mid_idx])
        return pd.DataFrame(selected).reset_index(drop=True)

    @abstractmethod
    def _get_dataset_name(self) -> str: pass
    @abstractmethod
    def _get_transform(self): pass
    @abstractmethod
    def _load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: pass
    @abstractmethod
    def _get_image(self, path: str): pass
    @abstractmethod
    def _get_save_path(self) -> Path: pass

class KermanyDatasetSaver(DatasetSaver):
    def __init__(self, base_path: str, output_subdir: str = "kermany"):
        self.base_path = Path(base_path)
        self.output_subdir = output_subdir
        super().__init__()

    def _get_dataset_name(self) -> str: return "kermany"
    def _get_output_columns(self): return ["img", "PatientID", "label", "label_int", "n_frames"]
    def _get_save_path(self) -> Path: return PROCESSED_DATA_DIR / self.output_subdir
    def _get_transform(self): return lambda x: x

    def _load_raw_data(self):
        train_df = pd.read_csv(self.base_path / "train.csv")
        val_df   = pd.read_csv(self.base_path / "val.csv")
        test_df  = pd.read_csv(self.base_path / "test.csv")
        return train_df, val_df, test_df

    def _get_image(self, path: str):
        img = cv2.imread(path)
        if img is None: raise ValueError(f"Failed to read image: {path}")
        
        # Apply Artifact Removal
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        img_cleaned = RemoveRegistrationArtifactsPIL(img_pil)

        # Convert to Grayscale and Normalize
        img_gray = np.array(img_cleaned.convert("L"))
        img_norm = cv2.normalize(img_gray, None, 0, 255, cv2.NORM_MINMAX)
        return np.uint8(img_norm)


class KermanyFlexDataset(Dataset):
    def __init__(
        self,
        data: pd.DataFrame,
        transform: Optional[Union[Callable, transforms.Compose]] = None
    ):
        self.data = data
        self.transform = transform if transform else self.get_transform()

    def __len__(self):
        return len(self.data)

    def get_transform(self):
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Resize(
                size=(224, 224),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True
            )
        ])

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        path = row["img"]

        label_int = int(row["label_int"])
        label_enum = KermanyLabel(label_int)

        sample = np.load(path)["img"]
        sample = self.transform(sample)

        return {
            "img": sample,
            "label": torch.tensor(label_int, dtype=torch.long),
            "label_name": label_enum.name.lower(),
            "patient_id": row["PatientID"],
            "idx": idx,
            "path": path,
            "n_frames": row["n_frames"]
        }

    def get_labels(self) -> np.ndarray:
        return self.data["label_int"].values
    
class KermanyDatasetLoader:
    def __init__(
        self,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        base_dir: str | Path = PROCESSED_DATA_DIR / "kermany",
        train_transform: Optional[Union[Callable, transforms.Compose]] = None,
        test_transform: Optional[Union[Callable, transforms.Compose]] = None,
        drop_last: bool = True,
    ):
        self.base_dir = Path(base_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.train_transform = train_transform
        self.test_transform = test_transform
        self.drop_last = drop_last

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def load_csvs(self):
        dfs = {split: pd.read_csv(self.base_dir / f"{split.value}.csv") for split in DatasetSplit}
        return dfs[DatasetSplit.TRAIN], dfs[DatasetSplit.VAL], dfs[DatasetSplit.TEST]

    def build_datasets(self):
        train_df, val_df, test_df = self.load_csvs()

        self.train_dataset = KermanyFlexDataset(train_df, self.train_transform)
        self.val_dataset = KermanyFlexDataset(val_df, self.test_transform)
        self.test_dataset = KermanyFlexDataset(test_df, self.test_transform)

        return self.train_dataset, self.val_dataset, self.test_dataset

    def build_full_dataset(self):
        train_df, val_df, test_df = self.load_csvs()
        full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        return KermanyFlexDataset(full_df, self.test_transform)

    def build_dataloaders(self, sampler=None, batch_sampler=None):
        if self.train_dataset is None:
            self.build_datasets()

        loader_args = {
            "dataset": self.train_dataset,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
        }

        if batch_sampler is not None:
            loader_args["batch_sampler"] = batch_sampler
        else:
            loader_args["batch_size"] = self.batch_size
            loader_args["sampler"] = sampler
            loader_args["shuffle"] = (sampler is None)
            loader_args["drop_last"] = self.drop_last

        train_loader = DataLoader(**loader_args)

        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

        test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

        return train_loader, val_loader, test_loader

    def build_fold_loaders(self, full_dataset: KermanyFlexDataset, train_idx, val_idx):
        train_dataset = deepcopy(full_dataset)
        val_dataset = deepcopy(full_dataset)

        train_dataset.transform = self.train_transform
        val_dataset.transform = self.test_transform

        train_sub = Subset(train_dataset, train_idx)
        val_sub = Subset(val_dataset, val_idx)

        assert train_sub.dataset is train_dataset
        assert val_sub.dataset is val_dataset
        assert train_sub.dataset is not val_sub.dataset, "Dataset leakage detected!"

        train_loader = DataLoader(
            train_sub,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last
        )

        val_loader = DataLoader(
            val_sub,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

        return train_loader, val_loader
    
## -------------------- BUILD DATASET --------------------
def run_builder(csv_root: str, is_test: bool = False):
    """
    Handles both full build and small subset build.
    """
    mode_name = "TEST" if is_test else "FULL"
    output_folder = "kermany_TEST" if is_test else "kermany"
    
    logger.info(f"Starting Kermany {mode_name} dataset builder...")
    
    saver = KermanyDatasetSaver(csv_root, output_subdir=output_folder)
    output_dir = saver._get_save_path()

    # Create dataset if it doesn't exist
    if all((output_dir / f"{s.value}.csv").exists() for s in DatasetSplit):
        logger.info(f"{mode_name} Dataset already exists. Skipping build.")
    else:
        # If test mode, limit to 5 samples per split
        limit = 5 if is_test else None
        saver.save_dataset(limit_per_split=limit)
        logger.info(f"{mode_name} build complete.")

    # Sanity Check for Test Mode
    if is_test:
        # Load the newly created small CSVs to verify
        df_test = pd.read_csv(output_dir / "val.csv")
        logger.info(f"Verified small dataset created with {len(df_test)} samples in Val split.")

# ==================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="full", choices=["full", "test"])
    args = parser.parse_args()

    run_builder(KERMANY_DATA_DIR, is_test=(args.mode == "test"))

    # Sanity Check Dataloader
    logger.info("Running DataLoader sanity check...")

    output_folder = "kermany"
    drop_last = True
    if args.mode == "test":
        output_folder = "kermany_TEST"
        drop_last = False

    loader_builder = KermanyDatasetLoader(
        batch_size=8,
        num_workers=2,
        base_dir=PROCESSED_DATA_DIR / output_folder,
        drop_last=drop_last
    )

    train_loader, val_loader, test_loader = loader_builder.build_dataloaders()

    batch = next(iter(train_loader))

    imgs = batch["img"]
    labels = batch["label"]
    label_names = batch["label_name"]

    logger.info(f"Train batch img shape: {imgs.shape}")   # [B, C, H, W]
    logger.info(f"Train batch labels shape: {labels.shape}")
    logger.info(f"Train batch labels: {labels.tolist()}")
    logger.info(f"Train batch label_names: {list(label_names)}")

    # check value range
    logger.info(f"Image min/max: {imgs.min().item():.4f} / {imgs.max().item():.4f}")

    # quick class histogram
    unique, counts = torch.unique(labels, return_counts=True)
    hist = {int(k): int(v) for k, v in zip(unique, counts)}
    logger.info(f"Batch label histogram: {hist}")

    logger.info("✅ DataLoader sanity check passed.")