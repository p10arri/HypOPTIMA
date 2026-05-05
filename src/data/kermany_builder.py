import os
import csv
import cv2
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm
from typing import Tuple, List, Optional, Callable, Union
from abc import ABC, abstractmethod

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.utils.enums import KermanyDatasetSplit, KermanyLabel

# PATHS
PROJ_ROOT = Path(__file__).resolve().parents[2]
KERMANY_DATA_DIR= PROJ_ROOT / "KERMANY"


# ------------------ DATASET SAVER BASE ------------------

class DatasetSaver(ABC):
    def __init__(self):
        self.dataset_name = self._get_dataset_name()
        self.transforms_npz = self._get_transform()
        self.output_columns = self._get_output_columns()

    @abstractmethod
    def _get_output_columns(self) -> List[str]:
        pass

    @abstractmethod
    def _get_dataset_name(self) -> str:
        pass

    @abstractmethod
    def _load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        pass

    @abstractmethod
    def _get_image(self, path: str) -> np.ndarray:
        pass

    @abstractmethod
    def _get_save_path(self) -> Path:
        pass

    @abstractmethod
    def _get_transform(self):
        pass

    def check_preprocessed_data_saved(self) -> bool:
        base = self._get_save_path()
        return all((base / f"{split.value}.csv").exists() for split in KermanyDatasetSplit)

    def _make_new_csv_file(self, name: Path):
        with open(f"{name}.csv", mode="w") as f:
            writer = csv.writer(f)
            writer.writerow(self.output_columns)

    def _append_to_csv_file(self, name: Path, row: pd.Series):
        with open(f"{name}.csv", mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([row.get(col, "") for col in self.output_columns])

    def save_dataset(self):
        train_df, val_df, test_df = self._load_raw_data()
        splits = [(KermanyDatasetSplit.TRAIN, train_df),
                  (KermanyDatasetSplit.VAL, val_df),
                  (KermanyDatasetSplit.TEST, test_df)]

        for split_enum, df in splits:
            save_path = self._get_save_path() / split_enum.value
            os.makedirs(save_path, exist_ok=True)

            csv_name = self._get_save_path() / split_enum.value
            self._make_new_csv_file(csv_name)

            with tqdm(df.iterrows(), total=len(df), desc=f"Processing {split_enum.name}") as pbar:
                for i, row in pbar:
                    img_path = row["sample_path"]

                    img = self._get_image(img_path)
                    img = self.transforms_npz(img)

                    img_name = save_path / f"img_{i+1}.npz"
                    row_out = row.copy()
                    row_out["img"] = str(img_name)

                    self._append_to_csv_file(csv_name, row_out)
                    np.savez(img_name, img=img)


# ------------------ KERMANY SAVER ------------------

class KermanyDatasetSaver(DatasetSaver):
    def __init__(self, dataset_root: str | Path):
        self.dataset_root = Path(dataset_root)
        super().__init__()

    def _get_dataset_name(self) -> str:
        return "kermany"

    def _get_save_path(self) -> Path:
        return PROCESSED_DATA_DIR

    def _get_output_columns(self) -> List[str]:
        return ["img", "sample_path", "label", "label_int", "patient_id", "frame_id"]

    def _get_transform(self):
        # You can normalize / resize here if you want to store resized npz
        return lambda x: x

    def _parse_filename(self, filepath: Path):
        """
        Expected: class-PatientID-bscanframe.jpeg
        Example: CNV-12345-10.jpeg
        """
        name = filepath.stem  # removes extension
        parts = name.split("-")

        if len(parts) < 3:
            return None, None, None

        label = parts[0]
        patient_id = parts[1]
        frame_id = parts[2]

        return label, patient_id, frame_id

    def _scan_split_folder(self, split: KermanyDatasetSplit) -> pd.DataFrame:
        split_dir = self.dataset_root / split.value
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")

        rows = []

        for class_name in ["CNV", "DME", "DRUSEN", "NORMAL"]:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                print(f"[WARNING] Missing class folder: {class_dir}")
                continue

            for img_path in class_dir.glob("*.*"):
                if img_path.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
                    continue

                label_str, patient_id, frame_id = self._parse_filename(img_path)

                if label_str is None:
                    print(f"[WARNING] Bad filename format: {img_path.name}")
                    continue

                label_enum = KermanyLabel.from_name(label_str)

                rows.append({
                    "sample_path": str(img_path),
                    "label": label_enum.name,
                    "label_int": label_enum.value,
                    "patient_id": patient_id,
                    "frame_id": frame_id
                })

        return pd.DataFrame(rows)

    def _load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_df = self._scan_split_folder(KermanyDatasetSplit.TRAIN)
        val_df   = self._scan_split_folder(KermanyDatasetSplit.VAL)
        test_df  = self._scan_split_folder(KermanyDatasetSplit.TEST)

        return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

    def _get_image(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise ValueError(f"Failed to read image: {path}")

        # Normalize to [0,255]
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img = np.uint8(img)

        return img


# ------------------ FLEX DATASET ------------------

class KermanyFlexDataset(Dataset):
    def __init__(self, data: pd.DataFrame, transform: Optional[Callable] = None):
        self.data = data
        self.transform = transform if transform else self.get_transform()

    def __len__(self):
        return len(self.data)

    def get_transform(self):
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
        ])

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        npz_path = row["img"]

        sample = np.load(npz_path)["img"]
        sample = self.transform(sample)

        label_int = int(row["label_int"])
        label_enum = KermanyLabel(label_int)

        return {
            "img": sample,
            "label": torch.tensor(label_int, dtype=torch.long),
            "label_name": label_enum.name.lower(),
            "patient_id": row["patient_id"],
            "frame_id": row["frame_id"],
            "path": npz_path,
            "idx": idx
        }

    def get_labels(self):
        return self.data["label_int"].values


# ------------------ DATASET LOADER ------------------

class KermanyDatasetLoader:
    def __init__(
        self,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        base_dir: str | Path = PROCESSED_DATA_DIR,
        train_transform: Optional[Callable] = None,
        test_transform: Optional[Callable] = None,
        drop_last: bool = True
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
        train_df = pd.read_csv(self.base_dir / "train.csv")
        val_df   = pd.read_csv(self.base_dir / "val.csv")
        test_df  = pd.read_csv(self.base_dir / "tst.csv")
        return train_df, val_df, test_df

    def build_datasets(self):
        train_df, val_df, test_df = self.load_csvs()

        self.train_dataset = KermanyFlexDataset(train_df, self.train_transform)
        self.val_dataset   = KermanyFlexDataset(val_df, self.test_transform)
        self.test_dataset  = KermanyFlexDataset(test_df, self.test_transform)

        return self.train_dataset, self.val_dataset, self.test_dataset

    def build_dataloaders(self):
        if self.train_dataset is None:
            self.build_datasets()

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last
        )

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


def run_kermany_builder(dataset_root: str | Path):
    saver = KermanyDatasetSaver(dataset_root)

    if saver.check_preprocessed_data_saved():
        print(f"[INFO] Dataset already processed at {saver._get_save_path()}")
        return

    print(f"[INFO] Processing dataset from: {dataset_root}")
    print(f"[INFO] Output folder: {saver._get_save_path()}")

    saver.save_dataset()
    print("[INFO] Dataset processing finished.")


if __name__ == "__main__":
    # Example usage:
    # dataset_root should contain: train/, val/, tst/
    dataset_root = "/path/to/KERMANY"

    run_kermany_builder(dataset_root)

    loader = KermanyDatasetLoader(batch_size=16, num_workers=4)
    train_loader, val_loader, test_loader = loader.build_dataloaders()

    batch = next(iter(train_loader))
    print(batch["img"].shape, batch["label"])