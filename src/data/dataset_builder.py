import os
import csv
import torch
import cv2
import numpy as np
import pandas as pd
import pydicom as dicom
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, List, Union, Optional, Callable, Any
from abc import ABC, abstractmethod

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from sklearn.model_selection import StratifiedKFold

from src.utils.enums import DatasetSplit, NineClassesLabel

PROJ_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("/optima/data")
PROCESSED_DATA_DIR = PROJ_ROOT / "OPTIMA" / "processed"
PRIVATE_FOLDER =  PROJ_ROOT / ".private"
CSV_FILE = PRIVATE_FOLDER / "OPTIMA_15abr_all_vendors.csv"

OUTPUT_COLUMNS = ["img", "FileSetId", "label", "label_int", "n_frames"]

def merge_full_dataset(output_path=CSV_FILE):
    if os.path.exists(output_path):
        print(f"Dataset already exists: {output_path}")
        return

    directory = output_path.parent
    basename = output_path.stem
    files = list(directory.glob(f"*{basename}*"))
    
    combined_df = pd.concat(map(pd.read_csv, files), ignore_index=True)
    combined_df.to_csv(output_path, index=False)
    print(f"Full merge dataset saved to: {output_path}")

class DatasetSaver(ABC):
    def __init__(self):
        self.dataset_name = self._get_dataset_name()
        self.transforms_npz = self._get_transform()

    def check_preprocessed_data_saved(self) -> bool:
        base = PROCESSED_DATA_DIR / self.dataset_name
        # Use DatasetSplit enum for check
        return all((base / f"{split.value}.csv").exists() for split in DatasetSplit)

    def _make_new_csv_file(self, name: Path):
        with open(f"{name}.csv", mode='w') as file:
            writer = csv.writer(file)
            writer.writerow(OUTPUT_COLUMNS)

    def _append_to_csv_file(self, name: Path, row: pd.Series):
        with open(f"{name}.csv", mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([row.get(col, "") for col in OUTPUT_COLUMNS])

    def save_dataset(self):
        data_splits = self._load_raw_data() # (train_df, val_df, test_df)
        
        for split_enum, df in zip(DatasetSplit, data_splits):
            save_path = self._get_save_path() / split_enum.value
            os.makedirs(save_path, exist_ok=True)

            csv_name = self._get_save_path() / split_enum.value
            self._make_new_csv_file(csv_name)
            
            with tqdm(df.iterrows(), total=len(df), desc=f"Processing {split_enum.name} set") as pbar:
                for i, row in pbar:
                    image_path = row["sample_path"]
                    img = self._get_image(image_path)
                    img = self.transforms_npz(img)

                    img_name = f"{save_path}/img_{i+1}.npz"
                    row_out = row.copy()
                    row_out["img"] = str(img_name)

                    self._append_to_csv_file(csv_name, row_out)
                    np.savez(img_name, img=img)

    @abstractmethod
    def _get_transform(self): pass
    @abstractmethod
    def _get_dataset_name(self) -> str: pass
    @abstractmethod
    def _load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: pass
    @abstractmethod
    def _get_image(self, path: str): pass
    @abstractmethod
    def _get_save_path(self) -> Path: pass

class NineClassesDatasetSaver(DatasetSaver):
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)
        super().__init__()

    def _get_dataset_name(self) -> str:
        return "nineclasses"

    def _load_raw_data(self):
        random_state = 42
        df = pd.read_csv(self.csv_path)

        missing_mask = ~df["sample_path"].apply(os.path.exists)
        df_valid = df.loc[~missing_mask].reset_index(drop=True)

        sgkf = StratifiedKFold(n_splits=4, shuffle=True, random_state=random_state)
        train_idx, val_idx = next(sgkf.split(df_valid, y=df_valid["label_int"]))
        
        train_df = df_valid.iloc[train_idx].reset_index(drop=True)
        val_df = df_valid.iloc[val_idx].reset_index(drop=True)

        test_size = int(0.1 * len(train_df))
        test_df = train_df.sample(test_size, random_state=random_state)
        train_df = train_df.drop(test_df.index).reset_index(drop=True)
        
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

    def _get_image(self, path: str):
        dicom_file = dicom.dcmread(path)
        image = dicom_file.pixel_array
        if len(image.shape) > 2:
            # timeseries/volumetric data ignored. Select middle bscan from volume
            image = image[image.shape[0] // 2]
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        return np.uint8(image)

    def _get_save_path(self):
        return Path(PROCESSED_DATA_DIR) / "nineclasses"
    
    def _get_transform(self):
        return lambda x: x    

class FlexDataset(Dataset):
    def __init__(self, data: pd.DataFrame, transform: Optional[Union[Callable, transforms.Compose]] = None):
        self.data = data
        self.transform = transform if transform else self.get_transform()

    def __len__(self):
        return len(self.data)
    
    def get_transform(self):
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Resize(size=(224, 224),
                              interpolation=InterpolationMode.BICUBIC,
                              antialias=True)
        ])

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        path = row["img"]
        
        # Professional Enum handling for labels
        label_int = int(row["label_int"])
        label_enum = NineClassesLabel(label_int)

        sample = np.load(path)["img"]
        sample = self.transform(sample)

        return {
            "img": sample,
            "label": torch.tensor(label_int, dtype=torch.long),
            "label_name": label_enum.name.lower(), # Getting name via Enum
            "fileset": row["FileSetId"],
            "idx": idx,
            "path": path
        }

    def get_labels(self) -> np.ndarray:
        return self.data["label_int"].values

class NineClassesDatasetLoader:
    def __init__(self, 
                 batch_size: int = 32,
                 num_workers: int = 4,
                 pin_memory: bool = True,
                 image_size: tuple[int,int] = (224, 224),
                 base_dir: str | Path = PROCESSED_DATA_DIR / "nineclasses",
                 train_transform: Optional[Union[Callable, transforms.Compose]] = None,
                 test_transform: Optional[Union[Callable, transforms.Compose]] = None,
                 drop_last: bool = True,
                ):

        self.base_dir = Path(base_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.image_size = image_size
    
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

        self.train_dataset = FlexDataset(train_df, self.train_transform)
        self.val_dataset = FlexDataset(val_df, self.test_transform)
        self.test_dataset = FlexDataset(test_df, self.test_transform)

        return self.train_dataset, self.val_dataset, self.test_dataset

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
            loader_args["shuffle"] = (sampler is None) # Shuffle if no custom sampler
            loader_args["drop_last"] = self.drop_last

        train_loader = DataLoader(**loader_args)


        val_loader = DataLoader(
            self.val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=self.pin_memory
        )

        test_loader = DataLoader(
            self.test_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=self.pin_memory
        )

        return train_loader, val_loader, test_loader