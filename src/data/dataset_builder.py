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

from loguru import logger
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from copy import deepcopy
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.utils.enums import DatasetSplit, NineClassesLabel


PROJ_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("/optima/data")
PROCESSED_DATA_DIR = PROJ_ROOT / "OPTIMA" / "processed"
PRIVATE_FOLDER =  PROJ_ROOT / ".private"
CSV_FILE = PRIVATE_FOLDER / "OPTIMA_15abr_all_vendors.csv"

# # DEBUG PRINT
# print(f"--- PATH VERIFICATION ---")
# print(f"PROJ_ROOT: {PROJ_ROOT}")
# print(f"PROCESSED_DATA_DIR: {PROCESSED_DATA_DIR}")
# print(f"CSV EXISTS? {CSV_FILE.exists()} ({CSV_FILE})")
# print(f"-------------------------")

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
        self.output_columns = self._get_output_columns()

    @abstractmethod
    def _get_output_columns(self) -> List[str]: pass

    def check_preprocessed_data_saved(self) -> bool:
        base = self._get_save_path()
        # Use DatasetSplit enum for check
        return all((base / f"{split.value}.csv").exists() for split in DatasetSplit)

    def _make_new_csv_file(self, name: Path):
        with open(f"{name}.csv", mode='w') as file:
            writer = csv.writer(file)
            writer.writerow(self.output_columns)

    def _append_to_csv_file(self, name: Path, row: pd.Series):
        with open(f"{name}.csv", mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([row.get(col, "") for col in self.output_columns])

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

    def _get_output_columns(self):
        return ["img", "FileSetId", "label", "label_int", "n_frames"]
    
    def _load_raw_data(self):
        random_state = 42
        df = pd.read_csv(self.csv_path)

        missing_mask = ~df["sample_path"].apply(os.path.exists)
        df_valid = df.loc[~missing_mask].reset_index(drop=True)

        # Split train_val 70% and test 30%
        trainval_df, test_df = train_test_split(df_valid, test_size=0.30, stratify=df_valid["label_int"], random_state=random_state)
        trainval_df = trainval_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        # Stratified Train Val split
        sgkf = StratifiedKFold(n_splits=4, shuffle=True, random_state=random_state)
        train_idx, val_idx = next(sgkf.split(trainval_df, y=trainval_df["label_int"]))
        
        train_df = trainval_df.iloc[train_idx].reset_index(drop=True)
        val_df = trainval_df.iloc[val_idx].reset_index(drop=True)
        
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

    def _get_image(self, path: str):
        dicom_file = dicom.dcmread(path)
        #  FIX MISSING TAGS FOR NON-STANDARD DICOMS 
        # Manually add the missing 'Samples per Pixel' tag
        if 'SamplesPerPixel' not in dicom_file:
            dicom_file .SamplesPerPixel = 1
        # Some files might also miss 'PlanarConfiguration' or 'PhotometricInterpretation'
        if 'PhotometricInterpretation' not in dicom_file :
            dicom_file .PhotometricInterpretation = "MONOCHROME2"
        
        # Read file
        try:
            image = dicom_file.pixel_array
        except Exception as e:
            # Provide a more descriptive error for debugging
            raise ValueError(f"DICOM read failed for {path}. Internal Error: {e}")
        
        if len(image.shape) > 2:
            image = image[image.shape[0] // 2] # center of volume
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

    def build_full_dataset(self):
        """Combines all splits into a single FlexDataset for K-Fold CV."""
        train_df, val_df, test_df = self.load_csvs()
        full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        
        # Use test_transform (no aug) by default for the pool. Specific transforms during run_fold
        return FlexDataset(full_df, self.test_transform)
    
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
    
    def build_fold_loaders(self, full_dataset: FlexDataset, train_idx, val_idx):
        """Creates DataLoaders for a specific fold's indices."""

        # Create independent dataset copies
        train_dataset = deepcopy(full_dataset)
        val_dataset   = deepcopy(full_dataset)

        train_dataset.transform = self.train_transform
        val_dataset.transform   = self.test_transform

        train_sub = Subset(train_dataset, train_idx)
        val_sub   = Subset(val_dataset, val_idx)

        # Sanity check
        assert train_sub.dataset is train_dataset
        assert val_sub.dataset is val_dataset
        assert train_sub.dataset is not val_sub.dataset, "Dataset leakage detected!"

        # print(f"[DEBUG] train dataset id = {id(train_dataset)}")
        # print(f"[DEBUG] val dataset id   = {id(val_dataset)}")

                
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
    
    def build_stratified_subsets(self, samples_per_class: int = 2):
        """
        Creates stratified subsets for fast development.
        Ensures every class in NineClassesLabel is present in both train and val.
        """
        if self.train_dataset is None:
            self.build_datasets()

        def get_strat_indices(df: pd.DataFrame):
            strat_indices = []
            # Get stratified indixes
            for class_id in NineClassesLabel.class_ids():
                class_rows = df[df["label_int"] == class_id]
                if len(class_rows) > 0:
                    selected = class_rows.index[:min(len(class_rows), samples_per_class)] # Positional index
                    strat_indices.extend(df.index.get_indexer(selected).tolist())
                else:
                    print(f"Warning: Class {class_id} ({NineClassesLabel(class_id).name}) missing from split.")
            
            return strat_indices
        
        train_strat_idx = get_strat_indices(self.train_dataset.data)
        val_strat_idx = get_strat_indices(self.val_dataset.data)

        # Create Subsets
        self.train_dataset = torch.utils.data.Subset(self.train_dataset, train_strat_idx)
        self.val_dataset = torch.utils.data.Subset(self.val_dataset, val_strat_idx)

        return self.train_dataset, self.val_dataset
    
## -------------------- BUILD 3D DATASET --------------------
def run_test_builder(csv_path: str, max_samples_per_split: int = 5):
    """
    Build a small 2D dataset subset for debugging purposes.
    """

    print("Running TEST dataset builder (2D small subset)...")

    saver = NineClassesDatasetSaver(csv_path=csv_path)
    print(f"Target Dataset: {saver._get_dataset_name()}")

    # Redirect output folder
    test_base_dir = saver._get_save_path().parent / "nineclasses_TEST"
    saver._get_save_path = lambda: test_base_dir

    if saver.check_preprocessed_data_saved():
        print(f"Dataset already exists at {test_base_dir}. Skipping build.")
    else:
        print(f"Target Directory: {test_base_dir}")

        # Load raw splits
        train_df, val_df, test_df = saver._load_raw_data()

        # Subsample each split for debugging
        train_small = train_df.sample(min(max_samples_per_split, len(train_df)), random_state=42)
        val_small   = val_df.sample(min(max_samples_per_split, len(val_df)), random_state=42)
        test_small  = test_df.sample(min(max_samples_per_split, len(test_df)), random_state=42)

        # Override loader for test run
        saver._load_raw_data = lambda: (train_small, val_small, test_small)

        saver.save_dataset()
        print("\nDataset build complete.")
    
    print("-" * 50)

def run_full_builder(csv_path: str):
    """
    Build full 2D dataset.
    """

    print("Running FULL dataset builder (2D)...")

    # Ensure merged CSV exists
    if not Path(csv_path).exists():
        print(f"CSV not found at {csv_path}. Attempting merge...")
        merge_full_dataset()

    saver = NineClassesDatasetSaver(csv_path=csv_path)
    print(f"Target Dataset: {saver._get_dataset_name()}")

    if saver.check_preprocessed_data_saved():
        print("Dataset already exists. Skipping build.")
    else:
        saver.save_dataset()
        print("Full dataset creation complete.")

## ----------------------------------------------------------------
## -------------------- 3D DATASET INTEGRATION --------------------
## ----------------------------------------------------------------

class NineClasses3dDatasetSaver(NineClassesDatasetSaver):
    def __init__(self, csv_path: str):
        super().__init__(csv_path)

    def _get_dataset_name(self) -> str:
        return "nineclasses3D"
    
    def _get_output_columns(self):
        return ["img", "FileSetId", "label", "label_int", "n_frames", "slice_idx"]
    
    def _get_save_path(self) -> Path:
        return Path(PROCESSED_DATA_DIR) / "nineclasses3D"

    def _get_image(self, path: str):
        """Returns the entire pixel array (multi-frame)."""
        dicom_file = dicom.dcmread(path)        
        #  FIX MISSING TAGS FOR NON-STANDARD DICOMS 
        # Manually add the missing 'Samples per Pixel' tag
        if 'SamplesPerPixel' not in dicom_file:
            dicom_file .SamplesPerPixel = 1
        # Some files might also miss 'PlanarConfiguration' or 'PhotometricInterpretation'
        if 'PhotometricInterpretation' not in dicom_file :
            dicom_file .PhotometricInterpretation = "MONOCHROME2"
        
        # Read file
        try:
            volume = dicom_file.pixel_array
        except Exception as e:
            # Provide a more descriptive error for debugging
            raise ValueError(f"DICOM read failed for {path}. Internal Error: {e}")
        
        # Ensure shape [Frames, H, W]
        if len(volume.shape) == 2:
            volume = np.expand_dims(volume, axis=0)
        return volume

    def _get_volume_and_metadata(self, path: str):
        dicom_file = dicom.dcmread(path)
        
        # Access Spacing Between Slices (0018, 0088)
        # Default to a sensible value if missing (e.g., 0.12)
        slice_spacing = float(dicom_file.get("SpacingBetweenSlices", 0.12))
        
        if 'SamplesPerPixel' not in dicom_file:
            dicom_file.SamplesPerPixel = 1
        
        try:
            volume = dicom_file.pixel_array
            if len(volume.shape) == 2:
                volume = np.expand_dims(volume, axis=0)
        except Exception as e:
            raise ValueError(f"DICOM read failed: {e}")
            
        return volume, slice_spacing

    def save_dataset(self):
        data_splits = self._load_raw_data()
        target_depth_mm = 3.0 # The physical depth wanted
        target_slices = 20 # the smallest amount of samples for a 3mm depth found in the test dataset was 24. Set now to 20 to make sure it doesn break

        for split_enum, df in zip(DatasetSplit, data_splits):
            save_path = self._get_save_path() / split_enum.value
            os.makedirs(save_path, exist_ok=True)

            csv_name = self._get_save_path() / split_enum.value
            self._make_new_csv_file(csv_name)
            
            # Counter for unique file naming across the whole split
            global_img_count = 0
            
            with tqdm(df.iterrows(), total=len(df), desc=f"Processing {split_enum.name}") as pbar:
                for i, row in pbar:
                    image_path = row["sample_path"]
                    try:
                        # volume [N, H, W]
                        volume, spacing = self._get_volume_and_metadata(row["sample_path"])
                        n_frames = volume.shape[0]
                        
                        # Calculate how many slices make up 3mm
                        slices_needed = int(np.round(target_depth_mm / spacing))
                        
                        # Center-crop range
                        center_idx = n_frames // 2
                        start_idx = max(0, center_idx - (slices_needed // 2))
                        end_idx = min(n_frames, start_idx + slices_needed)

                        # Extract the 3mm sub-volume
                        relevant_volume = volume[start_idx:end_idx]

                        # select fixed amount samples per relevant volume
                        n = len(relevant_volume)
                        
                        if n > target_slices:
                            # uniform index sampling
                            indices = np.linspace(0, n - 1, target_slices).astype(int)
                            selected_volume = relevant_volume[indices]
                        elif n< target_slices:
                            raise ValueError(f"FIXED TARGET SLICE OF {target_slices} TOO SMALL. THIS VOLUME HAS {n} FRAMES")
                        else:
                            selected_volume = relevant_volume

                        for frame_idx, img in enumerate(selected_volume):                          
                            # Normalize slice-wise
                            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
                            img = np.uint8(img)
                            
                            img = self.transforms_npz(img)

                            global_img_count += 1
                            img_filename = f"img_{global_img_count}.npz"
                            full_img_path = save_path / img_filename
                            
                            row_out = row.copy()
                            row_out["img"] = str(full_img_path)
                            row_out["n_frames"] = len(selected_volume) # Total in 3mm crop must be equal to target_slices
                            row_out["slice_idx"] = frame_idx 
                            row_out["spacing"] = spacing

                            self._append_to_csv_file(csv_name, row_out)
                            np.savez(full_img_path, img=img)
                            
                    except Exception as e:
                        print(f"Error processing {image_path}: {e}")
                        continue


class VolumeFlexDataset(Dataset):
    """
    Group slices by volume name and store the lists of paths. 
    Length of dataset should be equal to the number of volumes (same as 2D version)
    """
    def __init__(self, data: pd.DataFrame, transform: Optional[Callable] = None):
        self.data = data
        self.transform = transform if transform else self.get_transform()
         # Unique FileSetId for each volume
        self.volume_groups = self.data.groupby("FileSetId")
        self.volume_names = list(self.volume_groups.groups.keys())

    def __len__(self):
        return len(self.volume_names)

    def get_transform(self):
        return transforms.Compose([
            transforms.Lambda(lambda x: torch.from_numpy(x).float()),  # [D,H,W]
            ])
    
    def __getitem__(self, idx):
        vol_id = self.volume_names[idx]
        # Get all rows (slices) belonging to the volume
        group = self.volume_groups.get_group(vol_id).sort_values("slice_idx")
        
        slice_paths = group["img"].tolist()
        label_int = int(group["label_int"].iloc[0])

        volume_np = np.stack([np.load(p)["img"] for p in slice_paths])  # shape: [D, H, W]
        volume_tensor = torch.from_numpy(volume_np).float()

        # add channel dimension -> [C=1, D, H, W]
        volume_tensor = volume_tensor.unsqueeze(0)

        if self.transform:
            volume_tensor = self.transform(volume_np)
        else:
            volume_tensor = torch.from_numpy(volume_np).float().unsqueeze(1)
        
        
        return {
        "volume": volume_tensor, # list of 2 volumes if Contrastive
        "label": torch.tensor(label_int, dtype=torch.long),
        "file_set_id": vol_id,
        "n_slices": len(slice_paths)
        }
    

class NineClasses3DDatasetLoader(NineClassesDatasetLoader):
    def __init__(self, 
                 batch_size: int = 4, # Smaller batch size for 3D
                 num_workers: int = 4,
                 pin_memory: bool = True,
                 image_size: tuple[int,int] = (224, 224),
                 base_dir: str | Path = PROCESSED_DATA_DIR / "nineclasses3D",
                 train_transform: Optional[Callable] = None,
                 test_transform: Optional[Callable] = None,
                 drop_last: bool = True):
        
        super().__init__(batch_size, num_workers, pin_memory, image_size, 
                         base_dir, train_transform, test_transform, drop_last)

    def build_datasets(self):
        """Overrides to use VolumeFlexDataset."""
        train_df, val_df, test_df = self.load_csvs()

        self.train_dataset = VolumeFlexDataset(train_df, self.train_transform)
        self.val_dataset = VolumeFlexDataset(val_df, self.test_transform)
        self.test_dataset = VolumeFlexDataset(test_df, self.test_transform)

        return self.train_dataset, self.val_dataset, self.test_dataset

    def build_dataloaders(self, sampler=None, batch_sampler=None):
        if self.train_dataset is None:
            self.build_datasets()

        loader_args = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "batch_size": self.batch_size,
        }
        
        if batch_sampler is None:
            loader_args["batch_size"] = self.batch_size
            loader_args["sampler"] = sampler
            loader_args["shuffle"] = (sampler is None)
            loader_args["drop_last"] = self.drop_last

        train_loader = DataLoader(self.train_dataset, **loader_args)

        val_loader = DataLoader(
            self.val_dataset, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=self.num_workers, 
            pin_memory=self.pin_memory,
            drop_last=False
        )

        test_loader = DataLoader(
            self.test_dataset, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=self.num_workers, 
            pin_memory=self.pin_memory,
            drop_last=False
        )

        return train_loader, val_loader, test_loader
    
    def build_stratified_subsets(self, samples_per_class: int = 2):
        """
        Creates stratified subsets for fast development.
        Ensures every class in NineClassesLabel is present in both train and val.
        """
        if self.train_dataset is None:
            self.build_datasets()

        def get_strat_indices(volume_ds: pd.DataFrame):
            df = volume_ds.data
            # Get one representative label per volume
            vol_labels = df.groupby("FileSetId")["label_int"].first()

            strat_indices = []
            for class_id in NineClassesLabel.class_ids():
                # Find volume IDs belonging to class
                class_vols = vol_labels[vol_labels == class_id].index.tolist()
                if len(class_vols) > 0:
                    # Pick the first N volumes
                    selected_vols = class_vols[:min(len(class_vols), samples_per_class)]
                    # Convert these VolumeIDs back to integer index in volume_names
                    for v_id in selected_vols:
                        try:
                            idx = volume_ds.volume_names.index(v_id)
                            strat_indices.append(idx)
                        except ValueError:
                            continue
                else:
                    logger.warning(f"Class {class_id} missing from split.")
        
            return strat_indices
        
        train_strat_idx = get_strat_indices(self.train_dataset)
        val_strat_idx = get_strat_indices(self.val_dataset)

        # Create Subsets
        self.train_dataset = torch.utils.data.Subset(self.train_dataset, train_strat_idx)
        self.val_dataset = torch.utils.data.Subset(self.val_dataset, val_strat_idx)

        return self.train_dataset, self.val_dataset
    

## -------------------- BUILD 3D DATASET --------------------


def run_test_builder3d(csv_path: str, max_samples_per_split: int = 5):
    """
    Build a small subset of the dataset for debugging purposes.
    This avoids processing the full dataset.
    """

    print("Running TEST dataset builder (small subset)...")

    saver = NineClasses3dDatasetSaver(csv_path=csv_path)
    print(f"Target Directory: {saver._get_dataset_name()}")

    # Test path
    test_base_dir = saver._get_save_path().parent / "nineclasses3D_TEST"

    saver._get_save_path = lambda: test_base_dir

    if saver.check_preprocessed_data_saved():
        print(f"✅ Test dataset already exists at {test_base_dir}. Skipping build.")
    else:
        print(f"Target Directory: {test_base_dir}")

        # Load raw splits
        train_df, val_df, test_df = saver._load_raw_data()

        # Subsample each split
        train_small = train_df.sample(min(max_samples_per_split, len(train_df)), random_state=42)
        val_small   = val_df.sample(min(max_samples_per_split, len(val_df)), random_state=42)
        test_small  = test_df.sample(min(max_samples_per_split, len(test_df)), random_state=42)

        saver._load_raw_data = lambda: (train_small, val_small, test_small)

        saver.save_dataset()
        print("\n✅ Saving Complete. Now Verifying Data Structure...")
    print("-" * 50)


    # Verify and Return Info
    loader = NineClasses3DDatasetLoader(
        batch_size=2, 
        base_dir=test_base_dir,
        num_workers=0 # Sequential for debugging
    )

    train_ds, val_ds, _ = loader.build_datasets()
    
    for ds_name, ds in [("TRAIN", train_ds), ("VAL", val_ds)]:
        if len(ds) == 0:
            print(f"⚠️ {ds_name} set is empty!")
            continue

        print(f"\nChecking {ds_name} set ({len(ds)} volumes total):")
        
        # Take first volume sample
        sample = ds[0]
        vol_tensor = sample["volume"] # [N_slices, 3, 224, 224]
        
        print(f"  > FileSetId: {sample['file_set_id']}")
        print(f"  > Tensor Shape: {vol_tensor.shape} (Slices, C, H, W)")
        print(f"  > Label: {sample['label'].item()}")
        print(f"  > Number of Slices: {sample['n_slices']}")
        
        # Quick check for data corruption
        if torch.isnan(vol_tensor).any():
            print("  ⚠️ Warning: NaNs detected in volume!")
        else:
            print("      Mean Intensity: {:.2f}".format(vol_tensor.mean().item()))

    print("\n" + "-" * 50)
    print(f"Test Run successful. Data located at: {test_base_dir}")


def run_full_builder3d(csv_path: str):
    print("Running FULL dataset builder...")
    if not Path(csv_path).exists():
        print(f"CSV not found at {csv_path}. Attempting merge...")
        merge_full_dataset()
    saver = NineClasses3dDatasetSaver(csv_path=csv_path)
    print(f"Target Directory: {saver._get_dataset_name()}")

    if saver.check_preprocessed_data_saved():
        print("Dataset already exists. Skipping build.")
    else:
        saver.save_dataset()
        print("Full dataset creation complete.")



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="full", choices=["full", "test"])
    parser.add_argument("--csv", type=str, default=str(CSV_FILE))
    parser.add_argument("--test_samples", type=int, default=5)

    args = parser.parse_args()

    if args.mode == "test":
        run_test_builder(args.csv, max_samples_per_split=args.test_samples)
    else:
        run_full_builder(args.csv)

    # 3D case
    # if args.mode == "test":
    #     run_test_builder3d(args.csv, max_samples_per_split=args.test_samples)
    # else:
    #     run_full_builder3d(args.csv)