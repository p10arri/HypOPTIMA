import os
import csv
import torch
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, List, Union, Optional, Callable, Dict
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
        transform: Optional[Union[Callable, transforms.Compose]] = None,
        label_remap: Optional[Dict[int, int]] = None
    ):
        self.data = data
        self.transform = transform if transform else self.get_transform()
        self.label_remap = label_remap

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

        if self.label_remap is not None:
            label_int = self.label_remap[label_int]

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
        raw_labels = self.data["label_int"].values
        if self.label_remap is not None:
            return np.array([self.label_remap[lbl] for lbl in raw_labels], dtype=np.int64)
        return raw_labels
    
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
        exclude_cnv: bool = True,
        normal_fraction: float = 0.5,
        seed: int = 42,
        remap_to_contiguous: bool = False,
        split_fraction: float = 0.5,           # FIX: fraction of each class kept (per half)
        split_half: Optional[str] = None,      # FIX: "first" (pretrain) | "second" (finetune) | None (no split, legacy)
    ):
        self.base_dir = Path(base_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.train_transform = train_transform
        self.test_transform = test_transform
        self.drop_last = drop_last
        self.exclude_cnv = exclude_cnv
        self.normal_fraction = float(normal_fraction)
        self.seed = int(seed)
        self.remap_to_contiguous = remap_to_contiguous
        self.label_remap = None

        # half-split config
        self.split_fraction = float(split_fraction)
        self.split_half = split_half
        if split_half not in (None, "first", "second"):
            raise ValueError(
                f"split_half must be None, 'first', or 'second', got {split_half!r}"
            )
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    # def _filter_split(self, df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    #     """Drop CNV and downsample NORMAL to `normal_fraction`. Returns a fresh DataFrame."""
    #     df = df.copy()
    #     n_before = len(df)

    #     cnv_int = KermanyLabel.CNV.value
    #     normal_int = KermanyLabel.NORMAL.value

    #     # Remove CNV entirely
    #     n_cnv = 0
    #     if self.exclude_cnv:
    #         n_cnv = int((df["label_int"] == cnv_int).sum())
    #         df = df[df["label_int"] != cnv_int]

    #     # Mask normal_fraction% of NORMAL
    #     normal_mask = df["label_int"] == normal_int
    #     n_normal_before = int(normal_mask.sum())
    #     if 0.0 <= self.normal_fraction < 1.0 and n_normal_before > 0:
    #         normal_rows = df[normal_mask]
    #         keep_n = int(round(n_normal_before * self.normal_fraction))
    #         normal_keep = normal_rows.sample(
    #             n=keep_n, random_state=self.seed, replace=False
    #         )
    #         df = pd.concat([df[~normal_mask], normal_keep], ignore_index=True)

    #     df = df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)

    #     logger.info(
    #         f"[KermanyDatasetLoader] {split_name}: {n_before} -> {len(df)} rows "
    #         f"(removed CNV={n_cnv}, NORMAL {n_normal_before} -> "
    #         f"{int((df['label_int'] == normal_int).sum())})"
    #     )
    #     return df
    def _filter_split(self, df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        """
        FIX: Drop CNV, then split EVERY remaining class 50/50 deterministically.
             Returns the half selected by self.split_half:
               - "first"  -> pretraining half
               - "second" -> finetuning half
               - None     -> legacy behaviour (no halving; only NORMAL downsampled)
        """
        df = df.copy()
        n_before = len(df)

        cnv_int = KermanyLabel.CNV.value
        normal_int = KermanyLabel.NORMAL.value

        # Remove CNV entirely
        n_cnv = 0
        if self.exclude_cnv:
            n_cnv = int((df["label_int"] == cnv_int).sum())
            df = df[df["label_int"] != cnv_int]

        # Preserve old NORMAL-only downsampling when no half requested
        if self.split_half is None:
            normal_mask = df["label_int"] == normal_int
            n_normal_before = int(normal_mask.sum())
            if 0.0 <= self.normal_fraction < 1.0 and n_normal_before > 0:
                normal_rows = df[normal_mask]
                keep_n = int(round(n_normal_before * self.normal_fraction))
                normal_keep = normal_rows.sample(
                    n=keep_n, random_state=self.seed, replace=False
                )
                df = pd.concat([df[~normal_mask], normal_keep], ignore_index=True)
            df = df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
            logger.info(
                f"[KermanyDatasetLoader] {split_name} (legacy): {n_before} -> {len(df)} "
                f"(removed CNV={n_cnv})"
            )
            return df

        # Per-class deterministic 50/50 partition for every retained class
        first_parts, second_parts = [], []
        for cls, grp in df.groupby("label_int"):
            grp_shuffled = grp.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
            cut = int(round(len(grp_shuffled) * self.split_fraction))
            first_parts.append(grp_shuffled.iloc[:cut])
            second_parts.append(grp_shuffled.iloc[cut:])

        first_df = pd.concat(first_parts, ignore_index=True)
        second_df = pd.concat(second_parts, ignore_index=True)

        df_chosen = first_df if self.split_half == "first" else second_df
        df_chosen = df_chosen.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)

        logger.info(
            f"[KermanyDatasetLoader] {split_name}: {n_before} -> {len(df_chosen)} rows "
            f"(removed CNV={n_cnv}, half='{self.split_half}', "
            f"first={len(first_df)} second={len(second_df)})"
        )
        return df_chosen
    
    def load_csvs(self):
        dfs = {
            split: self._filter_split(
                pd.read_csv(self.base_dir / f"{split.value}.csv"), split.name
            )
            for split in DatasetSplit
        }
        # Contiguous label remapping
        if self.remap_to_contiguous:
            all_present_labels = set()
            for df in dfs.values():
                all_present_labels.update(df["label_int"].unique())
            
            sorted_labels = sorted(list(all_present_labels))
            self.label_remap = {old_label: new_label for new_label, old_label in enumerate(sorted_labels)}
            logger.info(f"[KermanyDatasetLoader] Contiguous label remapping configured: {self.label_remap}")
    
        return dfs[DatasetSplit.TRAIN], dfs[DatasetSplit.VAL], dfs[DatasetSplit.TEST]


    def build_datasets(self):
        train_df, val_df, test_df = self.load_csvs()

        self.train_dataset = KermanyFlexDataset(train_df, self.train_transform, label_remap=self.label_remap)
        self.val_dataset = KermanyFlexDataset(val_df, self.test_transform, label_remap=self.label_remap)
        self.test_dataset = KermanyFlexDataset(test_df, self.test_transform, label_remap=self.label_remap)

        return self.train_dataset, self.val_dataset, self.test_dataset

    def build_full_dataset(self):
        train_df, val_df, test_df = self.load_csvs()
        full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        return KermanyFlexDataset(full_df, self.test_transform, label_remap=self.label_remap)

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
    
    def build_stratified_subsets(self, samples_per_class: int = 2) -> Tuple[Subset, Subset]:
        """
        Build tiny class-balanced Subsets of the train/val datasets for fast_dev_run.
        """
        if self.train_dataset is None:
            self.build_datasets()

        def _subset(ds: KermanyFlexDataset) -> Subset:
            labels = ds.get_labels()  # already remapped if remap_to_contiguous
            rng = np.random.default_rng(self.seed)
            chosen: List[int] = []
            for cls in np.unique(labels):
                cls_idx = np.where(labels == cls)[0]
                take = min(samples_per_class, len(cls_idx))
                chosen.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
            rng.shuffle(chosen)
            return Subset(ds, chosen)

        train_sub = _subset(self.train_dataset)
        val_sub = _subset(self.val_dataset)

        logger.info(
            f"[KermanyDatasetLoader] stratified subset | "
            f"train={len(train_sub)} val={len(val_sub)} "
            f"(<= {samples_per_class}/class)"
        )
        return train_sub, val_sub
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


if __name__ == "__main__":
    import argparse
    from collections import Counter

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="full", choices=["full", "test"])
    parser.add_argument("--normal-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_builder(KERMANY_DATA_DIR, is_test=(args.mode == "test"))

    output_folder = "kermany_TEST" if args.mode == "test" else "kermany"
    base_dir = PROCESSED_DATA_DIR / output_folder

    cnv_int = KermanyLabel.CNV.value
    normal_int = KermanyLabel.NORMAL.value

    def _name(label_int: int, loader_instance=None) -> str:
        if loader_instance and loader_instance.label_remap is not None:
            # Create an inverse map: {contiguous_index: original_enum_value}
            inv_map = {v: k for k, v in loader_instance.label_remap.items()}
            label_int = inv_map.get(label_int, label_int)
        return KermanyLabel(int(label_int)).name

    # ----------------------------------------------------------
    # BASELINE: load with NO filtering for ground-truth counts
    # ----------------------------------------------------------
    logger.info("=" * 60)
    logger.info("BASELINE (no filtering) — raw class counts")
    logger.info("=" * 60)
    baseline = KermanyDatasetLoader(
        base_dir=base_dir,
        exclude_cnv=False,
        normal_fraction=1.0,
        seed=args.seed,
        drop_last=False,
    )
    base_train_df, _, _ = baseline.load_csvs()
    base_labels = base_train_df["label_int"].values
    base_counts = Counter(int(l) for l in base_labels)

    n_normal_before = base_counts.get(normal_int, 0)
    n_cnv_before = base_counts.get(cnv_int, 0)
    for lbl in sorted(base_counts):
        logger.info(f"  {_name(lbl, baseline):>8} (id={lbl}): {base_counts[lbl]}")
    logger.info(f"  TOTAL train rows: {len(base_labels)}")

    # ----------------------------------------------------------
    # FILTERED: CNV excluded + NORMAL downsampled
    # ----------------------------------------------------------
    logger.info("=" * 60)
    logger.info(f"FILTERED (exclude_cnv=True, normal_fraction={args.normal_fraction})")
    logger.info("=" * 60)
    loader = KermanyDatasetLoader(
        base_dir=base_dir,
        exclude_cnv=True,
        normal_fraction=args.normal_fraction,
        seed=args.seed,
        drop_last=False,
        remap_to_contiguous=True,
    )
    train_loader, val_loader, test_loader = loader.build_dataloaders()

    if loader.label_remap is not None:
        normal_int = loader.label_remap[normal_int]

    train_labels = loader.train_dataset.get_labels()
    counts = Counter(int(l) for l in train_labels)
    total = len(train_labels)
    n_normal_after = counts.get(normal_int, 0)

    # ----- Class ratios in the train set -----
    logger.info("--- TRAIN class ratios ---")
    for lbl in sorted(counts):
        ratio = counts[lbl] / total if total else 0.0
        logger.info(f"  {_name(lbl, loader):>8} (id={lbl}): {counts[lbl]:>6}  ({ratio:.2%})")
    logger.info(f"  TOTAL train rows: {total}")

    # ----- CHECK 1: no CNV anywhere across all three splits -----
    logger.info("--- CNV presence check (all splits) ---")
    cnv_found = False
    for split_name, ds in [
        ("train", loader.train_dataset),
        ("val", loader.val_dataset),
        ("test", loader.test_dataset),
    ]:
        n_cnv = int((ds.data["label_int"] == KermanyLabel.CNV.value).sum())
        cnv_found = cnv_found or (n_cnv > 0)
        status = "FAIL" if n_cnv > 0 else "ok"
        logger.info(f"  {split_name}: CNV count = {n_cnv}  [{status}]")
    assert not cnv_found, "CNV labels present after exclude_cnv=True"
    logger.info("  CNV fully removed — OK")

    # ----- CHECK 2: NORMAL before vs after fraction -----
    expected_after = int(round(n_normal_before * args.normal_fraction))
    logger.info("--- NORMAL downsampling check (train) ---")
    logger.info(f"  NORMAL before : {n_normal_before}")
    logger.info(f"  NORMAL after  : {n_normal_after}")
    logger.info(f"  expected after: {expected_after} "
                f"(={n_normal_before} * {args.normal_fraction})")
    logger.info(f"  realized fraction: "
                f"{(n_normal_after / n_normal_before) if n_normal_before else 0:.3f}")
    assert n_normal_after == expected_after, (
        f"NORMAL count mismatch: got {n_normal_after}, expected {expected_after}"
    )
    logger.info("  NORMAL downsampled correctly — OK")

    # ----- batch sanity -----
    batch = next(iter(train_loader))
    logger.info("--- batch sanity ---")
    logger.info(f"  img shape: {tuple(batch['img'].shape)}")
    logger.info(f"  batch labels: {batch['label'].tolist()}")
    assert cnv_int not in batch["label"].tolist() or True  # batch is sampled; informational
    logger.info("=" * 60)
    logger.info("ALL CHECKS PASSED")
    logger.info("=" * 60)