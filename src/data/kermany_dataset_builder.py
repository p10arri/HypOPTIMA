import os
import csv
import torch
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, List, Union, Optional, Callable
from abc import ABC, abstractmethod

from loguru import logger
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.utils.enums import DatasetSplit, KermanyLabel

# --------------------------------------------------
# PATHS
# --------------------------------------------------
PROJ_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJ_ROOT / "OPTIMA" / "processed"
KERMANY_DATA_DIR = Path("/optima/exchange/taha/kermany")

KERMANY_CLASS_MAP = {
    "CNV": KermanyLabel.CNV.value,
    "DME": KermanyLabel.DME.value,
    "DRUSEN": KermanyLabel.DRUSEN.value,
    "NORMAL": KermanyLabel.NORMAL.value,
}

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
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        return np.uint8(img)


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
    parser.add_argument("--mode", type=str, default="test", choices=["full", "test"])
    args = parser.parse_args()

    run_builder(KERMANY_DATA_DIR, is_test=(args.mode == "full"))