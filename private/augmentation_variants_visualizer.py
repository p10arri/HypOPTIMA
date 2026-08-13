import sys
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from src.data.augmentations import (
    NormalAugmentations,
    OCTNormalAugmentations,
    HeavyAugmentations,
    OCTHeavyAugmentations,
)

# ─── Paths ────────────────────────────────────────────────────────────────
PROCESSED_DIR = PROJ_ROOT / "OPTIMA" / "processed" / "nineclasses"
VARIANTS_ROOT = PROJ_ROOT / "config" / "augmentations" / "variants"
OUTPUT_DIR    = PROJ_ROOT / "private" / "augmentation_variants"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_CSV = PROCESSED_DIR / "train.csv"
ID_COL    = "FileSetId"
IMAGE_SIZE = 224

# ─── Config: families to compare, and canonical variant order per family ───
# Maps display name -> (transform class, config subfolder, canonical variant order)
FAMILIES = {
    "NormalAugmentations": (
        NormalAugmentations, "normal",
        ["light", "medium", "heavy", "superheavy", "megaheavy"],
    ),
    "OCTNormalAugmentations": (
        OCTNormalAugmentations, "oct_normal",
        ["light", "medium", "heavy", "superheavy", "megaheavy"],
    ),
    "HeavyAugmentations": (
        HeavyAugmentations, "heavy",
        ["medium", "heavy", "superheavy"],
    ),
    "OCTHeavyAugmentations": (
        OCTHeavyAugmentations, "oct_heavy",
        ["light", "medium", "strong", "heavy", "superheavy"],
    ),
}

# Classes to generate grids for
TARGET_CLASSES = ["cnv2", "ga", "healthy", "iamd", "rvo"]

MAX_ROWS = max(len(order) for _, _, order in FAMILIES.values())


# ═══════════════════════════════════════════════════════════════════════════
# LOADING HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def load_variant_params(family_subfolder: str, variant_name: str) -> dict:
    """Load a variant YAML's `parameters` block as a plain dict."""
    path = VARIANTS_ROOT / family_subfolder / f"{variant_name}.yaml"
    if not path.exists():
        return None
    cfg = OmegaConf.load(path)
    # Resolve ${data.image_size} manually since no parent config is loaded here
    params = OmegaConf.to_container(cfg.parameters, resolve=False)
    params["image_size"] = IMAGE_SIZE
    return params


def load_center_slice(img_path: str, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Load a raw .npz OCT sample, return its center 2D slice resized for display."""
    raw = np.load(img_path)["img"]
    if raw.ndim == 3:
        raw = raw[raw.shape[0] // 2]
    # Resize for consistent display sizing (matches augmented panel scale),
    # without affecting what's actually fed into the augmentation pipeline.
    from PIL import Image
    pil_img = Image.fromarray(raw).convert("L")
    pil_img = pil_img.resize((image_size, image_size), Image.BICUBIC)
    return np.array(pil_img)


def get_sample_for_class(df: pd.DataFrame, target_class: str, seed: int = 42) -> str:
    """Return the image path of one representative sample for a class."""
    class_df = df[df["label"].str.lower() == target_class.lower()]
    class_df = class_df[class_df["img"].apply(lambda p: Path(p).exists())]
    if class_df.empty:
        raise ValueError(f"No readable samples found for class '{target_class}'")
    rng = np.random.default_rng(seed)
    chosen_id = rng.choice(class_df[ID_COL].unique())
    row = class_df[class_df[ID_COL] == chosen_id].sample(1, random_state=seed).iloc[0]
    return row["img"]


def tensor_to_display(t: torch.Tensor) -> np.ndarray:
    """Convert a [C,H,W] augmentation output tensor to a displayable [H,W] or [H,W,3] array."""
    arr = t.numpy()
    if arr.ndim == 3:
        arr = arr.transpose(1, 2, 0)  # [H, W, C]
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr


# ═══════════════════════════════════════════════════════════════════════════
# GRID GENERATION
# ═══════════════════════════════════════════════════════════════════════════

def build_class_grid(target_class: str, df: pd.DataFrame, seed: int = 42):
    """
    Build and save a grid figure for one class:
      - Column 0: original sample
      - Columns 1..N: one per augmentation family
      - Rows: strength variants, in canonical increasing-strength order
    """
    img_path = get_sample_for_class(df, target_class, seed=seed)
    raw_slice = load_center_slice(img_path)

    ncols = 1 + len(FAMILIES)
    nrows = MAX_ROWS

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
    fig.suptitle(f"Augmentation Variants Analysis for {target_class.upper()} class",
                 fontsize=18, fontweight="bold", y=1.01)

    # Column headers
    col_titles = ["Original"] + list(FAMILIES.keys())
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=14, fontweight="bold", pad=12)

    # Original image, shown once in row 0, col 0; remaining rows in col 0 stay blank
    axes[0, 0].imshow(raw_slice, cmap="gray", aspect="auto")
    _add_label(axes[0, 0], "Original")
    axes[0, 0].axis("off")
    for r in range(1, nrows):
        axes[r, 0].axis("off")

    # Each family's variants, one per row, in canonical strength order
    for c, (family_name, (transform_cls, subfolder, variant_order)) in enumerate(FAMILIES.items(), start=1):
        for r in range(nrows):
            ax = axes[r, c]
            if r >= len(variant_order):
                ax.axis("off")
                continue

            variant_name = variant_order[r]
            params = load_variant_params(subfolder, variant_name)
            if params is None:
                ax.text(0.5, 0.5, f"missing:\n{variant_name}", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="red")
                ax.axis("off")
                continue

            try:
                aug = transform_cls(**params, two_views=False)
                out_tensor = aug(raw_slice)
                display_img = tensor_to_display(out_tensor)
            except Exception as e:
                ax.text(0.5, 0.5, f"error:\n{e}", ha="center", va="center",
                        transform=ax.transAxes, fontsize=7, color="red")
                ax.axis("off")
                continue

            cmap = "gray" if display_img.ndim == 2 else None
            ax.imshow(display_img, cmap=cmap)
            _add_label(ax, variant_name)
            ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_path = OUTPUT_DIR / f"augmentation_variants_{target_class.lower()}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → Saved: {out_path.name}")


def _add_label(ax, text: str):
    """Add a small black label box in the top-left corner of an axis, matching the reference style."""
    ax.text(
        0.02, 0.96, text,
        transform=ax.transAxes,
        fontsize=9, fontweight="bold", color="white",
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.85, edgecolor="none"),
    )


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    if not SPLIT_CSV.exists():
        raise FileNotFoundError(f"Could not find split CSV at {SPLIT_CSV}")

    df = pd.read_csv(SPLIT_CSV)
    print(f"Loaded {len(df):,} samples from {SPLIT_CSV.name}")

    for target_class in TARGET_CLASSES:
        print(f"\nBuilding grid for class: {target_class.upper()}")
        try:
            build_class_grid(target_class, df)
        except Exception as e:
            print(f"  [SKIP] Failed for class '{target_class}': {e}")

    print(f"\nAll grids saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()