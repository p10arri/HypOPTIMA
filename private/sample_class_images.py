from __future__ import annotations

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG — edit these to control the run
# ═══════════════════════════════════════════════════════════════════════════════
 
PROJ_ROOT = Path(__file__).resolve().parents[1]
 
DATASET      = "kermany"   # "kermany" or "nineclasses"
SPLIT        = "test"     # "train", "val", or "test"
IMAGE_SIZE   = 512         # output resolution (pixels)
SEED         = 42
DPI          = 300
 
# Override these to point at custom locations; leave as None to use the
# defaults derived from PROJ_ROOT / DATASET above.
PROCESSED_DIR = None   # e.g. Path("/custom/path/to/processed/kermany")
OUTPUT_DIR    = None   # e.g. Path("/custom/output/dir")
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
class LetterboxDisplayTransform:
    """
    Resizes an image to fit within (image_size, image_size) while preserving
    its original aspect ratio, then pads the shorter side with black to
    center it. No cropping, no distortion — used for visualization only,
    NOT for feeding the model (that still uses TestTransform).
    """
    def __init__(self, image_size: int = 512, pad_value: int = 0):
        self.image_size = image_size
        self.pad_value = pad_value

    def __call__(self, x: np.ndarray) -> np.ndarray:
        img = Image.fromarray(x)
        if img.mode != "L":
            img = img.convert("L")

        w, h = img.size
        scale = self.image_size / max(w, h)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        img_resized = img.resize((new_w, new_h), Image.BICUBIC)

        canvas = Image.new("L", (self.image_size, self.image_size), color=self.pad_value)
        offset = ((self.image_size - new_w) // 2, (self.image_size - new_h) // 2)
        canvas.paste(img_resized, offset)

        return np.array(canvas)
    
def resolve_id_col(df: pd.DataFrame) -> str:
    """Find the patient / volume identifier column, whatever the dataset calls it."""
    for candidate in ("PatientID", "FileSetId", "patient_id"):
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Could not find a patient/volume identifier column. "
        f"Available columns: {list(df.columns)}"
    )
 
 
def resolve_label_col(df: pd.DataFrame) -> str:
    """Find the human-readable class/label column, whatever the dataset calls it."""
    for candidate in ("label", "Class", "class", "label_name"):
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Could not find a label column. Available columns: {list(df.columns)}"
    )
 
 
def load_dataset_csv(processed_dir: Path, split: str) -> pd.DataFrame:
    csv_path = processed_dir / f"{split}.csv"
    if not csv_path.exists():
        available = [p.name for p in processed_dir.glob("*.csv")]
        raise FileNotFoundError(
            f"'{csv_path}' not found. Available CSVs in {processed_dir}: {available}"
        )
    return pd.read_csv(csv_path)
 
 
def load_center_slice(img_path: str) -> np.ndarray | None:
    """Load a raw .npz OCT sample and return its center 2D slice."""
    try:
        raw = np.load(img_path)["img"]
    except Exception as e:
        print(f"  [WARN] Failed to load {img_path}: {e}")
        return None
    if raw.ndim == 3:  # volumetric -> take center slice
        raw = raw[raw.shape[0] // 2]
    return raw
 
 
def prepare_display_array(raw: np.ndarray, image_size: int) -> np.ndarray:
    """
    Resize and normalize a raw grayscale slice to a [0, 1] float array
    ready for saving as a high-quality image.
 
    Prefers the project's TestTransform for consistency with what the model
    actually sees; falls back to a plain PIL resize if that import fails
    (e.g. when running this script outside the project environment).
    """
    try:
        sys.path.insert(0, str(PROJ_ROOT))
 
        transform = LetterboxDisplayTransform(image_size=image_size)
        tensor = transform(raw)
        arr = tensor.numpy()
        if arr.ndim == 3:
            arr = arr.transpose(1, 2, 0)  # [C, H, W] -> [H, W, C]
            if arr.shape[-1] == 1:
                arr = arr[..., 0]
    except Exception as e:
        print(f"  [WARN] TestTransform unavailable ({e}); falling back to plain resize.")
        from PIL import Image
 
        img = Image.fromarray(raw).convert("L").resize(
            (image_size, image_size), Image.BICUBIC
        )
        arr = np.array(img)
 
    arr = arr.astype(np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
    return arr
 
 
def sanitize_filename(name: str) -> str:
    return (
        str(name).strip().lower()
        .replace(" ", "_").replace("/", "-").replace("\\", "-")
    )
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# CORE EXPORT LOGIC
# ═══════════════════════════════════════════════════════════════════════════════
 
def export_class_samples(
    processed_dir: Path,
    output_dir: Path,
    split: str = "train",
    image_size: int = 512,
    seed: int = 42,
    dpi: int = 300,
) -> list[Path]:
    sample_dir = output_dir / "sample_images"
    sample_dir.mkdir(parents=True, exist_ok=True)
 
    print(f"Loading '{split}' split from {processed_dir} ...")
    df = load_dataset_csv(processed_dir, split)
 
    id_col = resolve_id_col(df)
    label_col = resolve_label_col(df)
    print(f"  Using id_col='{id_col}', label_col='{label_col}'")
 
    df = df[df["img"].apply(lambda p: Path(p).exists())]
    if df.empty:
        raise RuntimeError("No rows with existing image files were found on disk.")
 
    classes = sorted(df[label_col].unique(), key=lambda x: str(x))
    rng = np.random.default_rng(seed)
 
    print(f"Found {len(classes)} classes: {classes}")
 
    saved_paths: list[Path] = []
    for i, cls in enumerate(classes, start=1):
        class_df = df[df[label_col] == cls]
 
        # Prefer a random unique patient/volume (not just a random row) so we
        # don't systematically pick repeated slices from the same volume.
        unique_ids = class_df[id_col].unique()
        chosen_id = rng.choice(unique_ids)
        row = class_df[class_df[id_col] == chosen_id].sample(1, random_state=seed).iloc[0]
 
        raw = load_center_slice(row["img"])
        if raw is None:
            print(f"  [SKIP] class '{cls}': no valid image could be loaded.")
            continue
 
        arr = prepare_display_array(raw, image_size=image_size)
 
        fname = f"{i:02d}_{sanitize_filename(cls)}.png"
        path = sample_dir / fname
 
        plt.imsave(path, arr, cmap="gray", dpi=dpi)
        saved_paths.append(path)
        print(f"  → Saved: {path.name}  (class='{cls}', volume={chosen_id})")
 
    print(f"\nDone. {len(saved_paths)}/{len(classes)} class images saved to:\n  {sample_dir}")
    return saved_paths
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
 
def main():
    processed_dir = (
        Path(PROCESSED_DIR) if PROCESSED_DIR
        else PROJ_ROOT / "OPTIMA" / "processed" / DATASET
    )
    output_dir = (
        Path(OUTPUT_DIR) if OUTPUT_DIR
        else PROJ_ROOT / "private" / f"analysis_{DATASET}"
    )
 
    export_class_samples(
        processed_dir=processed_dir,
        output_dir=output_dir,
        split=SPLIT,
        image_size=IMAGE_SIZE,
        seed=SEED,
        dpi=DPI,
    )
 
 
if __name__ == "__main__":
    raw = np.load(PROJ_ROOT / "OPTIMA" / "processed" / DATASET / SPLIT / "img_1.npz")["img"]
    print(raw.shape, raw.dtype, raw.min(), raw.max())
    plt.imsave(PROJ_ROOT / "private" / f"analysis_{DATASET}" / "raw_check.png", raw, cmap="gray")
    
    main()