"""
Dataset Analysis Script
========================
Produces plots and CSV files for all stats shown in the dataset analysis logs,
plus two-view augmentation visualization of a healthy sample using HeavyAugmentations.

Output folder: .private/analysis/
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as mticker
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
PROJ_ROOT     = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJ_ROOT / "OPTIMA" / "processed" / "kermany"
PRIVATE_DIR   = PROJ_ROOT / "private"
OUTPUT_DIR    = PRIVATE_DIR / "analysis_kermany"

SPLIT_FILES = {
    "train": PROCESSED_DIR / "train.csv",
    "val":   PROCESSED_DIR / "val.csv",
    "test":  PROCESSED_DIR / "test.csv",
}

# Full CSV (for full-dataset analysis)
if "kermany" in str(PROCESSED_DIR):
    FULL_CSV = None 
else:
    FULL_CSV = PRIVATE_DIR / "OPTIMA_15abr_all_vendors.csv"

ID_COL = "PatientID" if "kermany" in str(PROCESSED_DIR) else "FileSetId"

# ─── Palette ──────────────────────────────────────────────────────────────────
SPLIT_COLORS = {
    "train": "#4C72B0",
    "val":   "#DD8452",
    "test":  "#55A868",
    "full":  "#C44E52",
}
CLASS_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52",
    "#8172B2", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974"
]

STYLE = {
    "figure.facecolor":  "white",
    "axes.facecolor":    "#F8F8F8",
    "axes.grid":         True,
    "grid.color":        "white",
    "grid.linewidth":    1.2,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.labelsize":    11,
    "axes.titlesize":    13,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "font.family":       "DejaVu Sans",
}
plt.rcParams.update(STYLE)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_splits():
    """Load train/val/test CSVs. Returns dict of DataFrames."""
    dfs = {}
    for split, path in SPLIT_FILES.items():
        if not path.exists():
            print(f"[WARN] {split}.csv not found at {path}. Skipping.")
            continue
        df = pd.read_csv(path)
        dfs[split] = df
        print(f"  Loaded {split}: {len(df):,} samples, {df[ID_COL].nunique():,} volumes")
    return dfs


def load_full():
    if FULL_CSV is None:
        frames = []
        for split, path in SPLIT_FILES.items():
            if path.exists():
                frames.append(pd.read_csv(path))
        if not frames:
            print("[WARN] No split CSVs found to merge into full dataset.")
            return None
        df = pd.concat(frames, ignore_index=True)
        print(f"  Loaded full dataset (merged splits): {len(df):,} samples")
        return df

    if not FULL_CSV.exists():
        print(f"[WARN] Full CSV not found: {FULL_CSV}")
        return None
    df = pd.read_csv(FULL_CSV)
    print(f"  Loaded full dataset: {len(df):,} samples")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    dist = df.groupby("label").size().reset_index(name="samples")
    dist["percentage"] = 100 * dist["samples"] / dist["samples"].sum()
    return dist.sort_values("label")


def patients_per_class(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("label")[ID_COL].nunique().reset_index(name="unique_volumes")


def slice_stats_global(df: pd.DataFrame) -> dict:
    if "n_frames" not in df.columns:
        return {}
    s = df["n_frames"]
    return {"min": s.min(), "max": s.max(), "mean": s.mean(),
            "median": s.median(), "std": s.std()}


def slice_stats_per_class(df: pd.DataFrame) -> pd.DataFrame:
    if "n_frames" not in df.columns:
        return pd.DataFrame()
    return (df.groupby("label")["n_frames"]
              .agg(["min", "max", "mean", "median", "std"])
              .round(2)
              .reset_index())


def save_csv(df: pd.DataFrame, name: str):
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False)
    print(f"  → CSV saved: {path.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 1 — CLASS DISTRIBUTION (samples & percentage) — one subplot per split
# ═══════════════════════════════════════════════════════════════════════════════

def plot_class_distribution(splits_dfs: dict):
    splits = list(splits_dfs.keys())
    n = len(splits)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, split in zip(axes, splits):
        df = splits_dfs[split]
        dist = class_distribution(df)
        color = SPLIT_COLORS.get(split, "#4C72B0")
        bars = ax.bar(dist["label"], dist["samples"], color=color,
                      edgecolor="white", linewidth=0.8, width=0.65, zorder=3)

        for bar, pct in zip(bars, dist["percentage"]):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                    f"{pct:.1f}%", ha="center", va="bottom",
                    fontsize=8, color="#333333")

        ax.set_title(f"{split.upper()}  (n={len(df):,})", fontweight="bold", pad=10)
        ax.set_xlabel("Class")
        ax.set_ylabel("Sample Count")
        ax.tick_params(axis="x", rotation=35)

    fig.suptitle("Class Distribution per Split", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "01_class_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 2 — STACKED COMPARISON: all splits side by side per class
# ═══════════════════════════════════════════════════════════════════════════════

def plot_split_comparison(splits_dfs: dict, full_df: pd.DataFrame | None):
    all_dfs = {**splits_dfs}
    if full_df is not None:
        all_dfs["full"] = full_df

    classes = sorted(splits_dfs[list(splits_dfs.keys())[0]]["label"].unique())
    x = np.arange(len(classes))
    width = 0.18
    n_splits = len(all_dfs)

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, (split, df) in enumerate(all_dfs.items()):
        dist = class_distribution(df).set_index("label")
        vals = [dist.loc[c, "samples"] if c in dist.index else 0 for c in classes]
        offset = (i - n_splits / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=split.upper(),
                      color=SPLIT_COLORS.get(split, "#999"), edgecolor="white",
                      linewidth=0.6, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylabel("Sample Count")
    ax.set_title("Sample Counts per Class across Splits", fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    _save_fig(fig, "02_split_comparison.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 3 — CLASS PERCENTAGE DISTRIBUTION (pie / donut) per split
# ═══════════════════════════════════════════════════════════════════════════════

def plot_class_percentage_pie(splits_dfs: dict, full_df: pd.DataFrame | None = None):
    # All splits have same stratified distribution — use full dataset for the single plot
    source_df = full_df if full_df is not None else pd.concat(splits_dfs.values(), ignore_index=True)
    dist = class_distribution(source_df).sort_values("label")

    fig, ax = plt.subplots(figsize=(8, 8))

    wedges, _, autotexts = ax.pie(
        dist["samples"],
        labels=None,
        colors=CLASS_PALETTE[:len(dist)],
        autopct=lambda p: f"{p:.1f}%",
        startangle=90,
        wedgeprops=dict(width=0.6, edgecolor="white", linewidth=1.5),
        pctdistance=0.75,
    )

    NARROW_THRESHOLD = 15  # degrees

    for wedge, autotext, label in zip(wedges, autotexts, dist["label"]):
        angle  = (wedge.theta1 + wedge.theta2) / 2
        span   = wedge.theta2 - wedge.theta1
        rad    = np.deg2rad(angle)
        ux, uy = np.cos(rad), np.sin(rad)

        if span < NARROW_THRESHOLD:
            # Short leader line from donut edge to label
            ax.annotate(
                "",
                xy=(ux * 1.02, uy * 1.02),     # start: just outside donut
                xytext=(ux * 1.18, uy * 1.18), # end: just before text
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8),
            )
            # Label + pct stacked, always horizontal, placed just past line end
            ha = "left" if ux > 0 else "right"
            ax.text(
                ux * 1.20, uy * 1.20,
                f"{label}\n{autotext.get_text()}",
                ha=ha, va="center",
                fontsize=8, rotation=0,
            )
            autotext.set_text("")  # hide the original autopct text

        else:
            # Pct inside, rotated radially; label just outside rim, horizontal
            rotation = angle + 180 if 90 < angle <= 270 else angle
            autotext.set_rotation(rotation)
            autotext.set_fontsize(9)
            autotext.set_ha("center")
            autotext.set_va("center")
            ax.text(
                ux * 1.12, uy * 1.12, label,
                ha="center", va="center",
                fontsize=9, rotation=0,
            )

    ax.set_title(
        "Class Percentage Distribution",
        fontsize=13, fontweight="bold", pad=20
    )
    fig.tight_layout()
    _save_fig(fig, "03_class_percentage_pie.png")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 4 — PATIENTS (UNIQUE VOLUMES) PER CLASS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_patients_per_class(splits_dfs: dict):
    splits = list(splits_dfs.keys())
    n = len(splits)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, split in zip(axes, splits):
        df = splits_dfs[split]
        ppc = patients_per_class(df)
        color = SPLIT_COLORS.get(split, "#4C72B0")
        ax.barh(ppc["label"], ppc["unique_volumes"], color=color,
                edgecolor="white", linewidth=0.8, zorder=3)
        for _, row in ppc.iterrows():
            ax.text(row["unique_volumes"] + 0.5, row["label"],
                    str(int(row["unique_volumes"])),
                    va="center", fontsize=9)
        ax.set_title(f"{split.upper()} — Unique Volumes per Class", fontweight="bold")
        ax.set_xlabel("Unique FileSetId (Volumes)")

    fig.suptitle("Patients / Unique Volumes per Class", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "04_patients_per_class.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 5 — GLOBAL SLICE STATS (bar chart: min/max/mean/median/std)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_global_slice_stats(splits_dfs: dict):
    stats_records = []
    for split, df in splits_dfs.items():
        gs = slice_stats_global(df)
        if gs:
            gs["split"] = split
            stats_records.append(gs)

    if not stats_records:
        print("  [SKIP] No n_frames column found — skipping slice stats plots.")
        return

    stats_df = pd.DataFrame(stats_records).set_index("split")
    metrics = ["min", "max", "mean", "median", "std"]
    x = np.arange(len(metrics))
    width = 0.22

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (split, row) in enumerate(stats_df.iterrows()):
        vals = [row[m] for m in metrics]
        offset = (i - len(stats_df) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=split.upper(),
               color=SPLIT_COLORS.get(split, "#999"),
               edgecolor="white", linewidth=0.6, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_ylabel("Slice Count (n_frames)")
    ax.set_title("Global Slice Statistics per Split", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, "05_global_slice_stats.png")
    save_csv(stats_df.reset_index(), "global_slice_stats.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 6 — SLICE STATS PER CLASS (heatmap-style table + bar for mean)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_slice_stats_per_class(splits_dfs: dict):
    for split, df in splits_dfs.items():
        spc = slice_stats_per_class(df)
        if spc.empty:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: mean ± std bar chart
        ax = axes[0]
        classes = spc["label"]
        means = spc["mean"]
        stds  = spc["std"]
        y = np.arange(len(classes))
        color = SPLIT_COLORS.get(split, "#4C72B0")
        ax.barh(y, means, xerr=stds, color=color, edgecolor="white",
                linewidth=0.7, capsize=4, zorder=3, alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(classes)
        ax.set_xlabel("n_frames (mean ± std)")
        ax.set_title(f"{split.upper()} — Mean ± Std Slices per Class", fontweight="bold")

        # Right: min/median/max range plot
        ax2 = axes[1]
        for i, row in spc.iterrows():
            ax2.plot([row["min"], row["max"]], [i, i],
                     color=color, linewidth=3, alpha=0.5)
            ax2.scatter(row["median"], i, color=color, s=60, zorder=5)
            ax2.scatter(row["mean"],   i, color="#E05C5C", s=40,
                        marker="D", zorder=6)
        ax2.set_yticks(range(len(spc)))
        ax2.set_yticklabels(spc["label"])
        ax2.set_xlabel("n_frames")
        ax2.set_title(f"{split.upper()} — Slice Range [min─median─max]", fontweight="bold")

        # Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker="o", color=color, label="Median", markersize=7, linestyle="None"),
            Line2D([0], [0], marker="D", color="#E05C5C", label="Mean", markersize=6, linestyle="None"),
            Line2D([0], [0], color=color, linewidth=3, alpha=0.5, label="Range [min, max]"),
        ]
        ax2.legend(handles=legend_elements, loc="lower right", fontsize=8)

        fig.suptitle(f"Slice Statistics per Class — {split.upper()}", fontsize=14, fontweight="bold")
        fig.tight_layout()
        _save_fig(fig, f"06_slice_stats_per_class_{split}.png")
        save_csv(spc, f"slice_stats_per_class_{split}.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 7 — IMBALANCE RATIO (dominant class / each class)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_imbalance_ratio(splits_dfs: dict):
    fig, axes = plt.subplots(1, len(splits_dfs), figsize=(7 * len(splits_dfs), 5))
    if len(splits_dfs) == 1:
        axes = [axes]

    for ax, (split, df) in zip(axes, splits_dfs.items()):
        dist = class_distribution(df).set_index("label")
        max_count = dist["samples"].max()
        ratios = (max_count / dist["samples"]).sort_values(ascending=False)

        color = SPLIT_COLORS.get(split, "#4C72B0")
        bars = ax.bar(ratios.index, ratios.values, color=color,
                      edgecolor="white", linewidth=0.8, zorder=3)

        for bar, val in zip(bars, ratios.values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05,
                    f"{val:.1f}×", ha="center", va="bottom", fontsize=8)

        ax.axhline(1.0, color="red", linewidth=1.2, linestyle="--", label="Balanced baseline")
        ax.set_title(f"{split.upper()} — Imbalance Ratio", fontweight="bold")
        ax.set_ylabel("max_class / class_count")
        ax.set_xlabel("Class")
        ax.tick_params(axis="x", rotation=35)
        ax.legend(fontsize=8)

    fig.suptitle("Class Imbalance Ratio per Split", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "07_imbalance_ratio.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 8 — SPLIT PROPORTIONS TABLE (summary CSV + visual table)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_split_summary_table(splits_dfs: dict, full_df: pd.DataFrame | None):
    rows = []
    total_in_splits = sum(len(df) for df in splits_dfs.values())

    for split, df in splits_dfs.items():
        n = len(df)
        rows.append({
            "Split":          split.upper(),
            "Samples":        n,
            "% of Total":     f"{100 * n / total_in_splits:.1f}%",
        })

    # Totals row
    rows.append({
        "Split":      "TOTAL",
        "Samples":    total_in_splits,
        "% of Total": "100.0%",
    })

    if full_df is not None:
        rows.append({
            "Split":      "FULL CSV",
            "Samples":    len(full_df),
            "% of Total": "—",
        })

    summary_df = pd.DataFrame(rows)
    save_csv(summary_df, "split_summary.csv")

    fig, ax = plt.subplots(figsize=(6, 0.7 * len(rows) + 1.5))
    ax.axis("off")

    tbl = ax.table(
        cellText=summary_df.values,
        colLabels=summary_df.columns,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 2.2)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        if r == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", fontweight="bold")
        elif summary_df.iloc[r - 1]["Split"] == "TOTAL":
            cell.set_facecolor("#D5E8D4")
            cell.set_text_props(fontweight="bold")
        elif summary_df.iloc[r - 1]["Split"] == "FULL CSV":
            cell.set_facecolor("#FFF2CC")
        elif r % 2 == 0:
            cell.set_facecolor("#EBF5FB")
        else:
            cell.set_facecolor("white")

    ax.set_title("Dataset Split Summary", fontweight="bold", fontsize=13, pad=15)
    fig.tight_layout()
    _save_fig(fig, "08_split_summary_table.png")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 9 — CLASS DISTRIBUTION CSVs (one per split)
# ═══════════════════════════════════════════════════════════════════════════════

def save_class_distribution_csvs(splits_dfs: dict, full_df: pd.DataFrame | None):
    all_dfs = {**splits_dfs}
    if full_df is not None:
        all_dfs["full"] = full_df

    for split, df in all_dfs.items():
        dist = class_distribution(df)
        save_csv(dist, f"class_distribution_{split}.csv")

    # Also save patients-per-class
    for split, df in splits_dfs.items():
        ppc = patients_per_class(df)
        save_csv(ppc, f"patients_per_class_{split}.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 10 — AUGMENTATION VISUALIZATION (HeavyAugmentations, two views)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_augmentation_views(splits_dfs: dict):
    """
    Load one healthy sample from the train split, apply HeavyAugmentations
    (two_views=True), and plot: original | view1 | view2.
    """
    try:
        sys.path.insert(0, str(PROJ_ROOT))
        from src.data.augmentations import HeavyAugmentations
    except ImportError as e:
        print(f"  [SKIP] Could not import HeavyAugmentations: {e}")
        _plot_augmentation_placeholder()
        return

    train_df = splits_dfs.get("train")
    if train_df is None:
        print("  [SKIP] No train split for augmentation plot.")
        return

    healthy_rows = train_df[train_df["label"].str.lower() == "healthy"]
    if healthy_rows.empty:
        print("  [SKIP] No healthy samples in train.")
        return

    # Pick first healthy sample with existing file
    sample_row = None
    for _, row in healthy_rows.iterrows():
        if Path(row["img"]).exists():
            sample_row = row
            break

    if sample_row is None:
        print("  [SKIP] No readable healthy sample found (img paths missing).")
        _plot_augmentation_placeholder()
        return

    # Load the raw image
    raw_img = np.load(sample_row["img"])["img"]  # uint8 grayscale [H, W]

    # Apply HeavyAugmentations with two_views=True
    aug = HeavyAugmentations(image_size=224, two_views=True)
    view1, view2 = aug(raw_img)

    # Convert tensors to numpy for display
    def to_display(t):
        arr = t.numpy()
        if arr.shape[0] in (1, 3):
            arr = arr.transpose(1, 2, 0)
        # Normalize to [0,1] for display
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        return arr

    v1 = to_display(view1)
    v2 = to_display(view2)
    orig_display = raw_img if raw_img.ndim == 2 else raw_img[..., 0]

    fig = plt.figure(figsize=(14, 5))
    fig.suptitle(
        "HeavyAugmentations — Two Contrastive Views of a Healthy Sample",
        fontsize=14, fontweight="bold"
    )
    gs = gridspec.GridSpec(1, 3, wspace=0.04)

    titles   = ["Original (center slice)", "Augmented View 1", "Augmented View 2"]
    images   = [orig_display, v1, v2]
    subtitles = ["No transform", "HeavyAugmentations()", "HeavyAugmentations()"]

    for i, (title, img, sub) in enumerate(zip(titles, images, subtitles)):
        ax = fig.add_subplot(gs[i])
        cmap = "gray" if img.ndim == 2 else None
        ax.imshow(img, cmap=cmap, aspect="auto")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel(sub, fontsize=8, color="#666")
        ax.axis("off")

    # Add dividers
    # for x_pos in [0.355, 0.673]:
    #     fig.add_artist(
    #         plt.Line2D([x_pos, x_pos], [0.05, 0.95],
    #                    transform=fig.transFigure,
    #                    color="#CCCCCC", linewidth=1.5, linestyle="--")
    #     )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "09_augmentation_two_views.png")
    print("  → Augmentation visualization saved.")


def _plot_augmentation_placeholder():
    """Saves a placeholder when the augmentation import fails."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(
        "HeavyAugmentations — Two Contrastive Views (Placeholder)\n"
        "Run this script from the project root with src/ on sys.path",
        fontsize=12, fontweight="bold", color="#C0392B"
    )
    labels = ["Original", "View 1 (HeavyAug)", "View 2 (HeavyAug)"]
    for ax, lbl in zip(axes, labels):
        ax.imshow(np.random.rand(224, 224), cmap="gray")
        ax.set_title(lbl, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    _save_fig(fig, "09_augmentation_two_views_placeholder.png")

# ═══════════════════════════════════════════════════════════════════════════════
# HELPER — Load and apply TestTransform to a raw .npz image
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_transform(img_path: str, image_size: int = 224) -> np.ndarray | None:
    """
    Load a raw .npz OCT volume, extract center slice, apply TestTransform,
    and return a displayable numpy array (H, W) or (H, W, 3).

    Parameters
    ----------
    img_path   : path to the .npz file (must contain key 'img')
    image_size : target size passed to TestTransform (default 224)
    """
    try:
        sys.path.insert(0, str(PROJ_ROOT))
        from src.data.augmentations import TestTransform
    except ImportError as e:
        print(f"  [WARN] Could not import TestTransform: {e}")
        return None

    try:
        raw = np.load(img_path)["img"]          # [H, W] or [D, H, W]
    except Exception as e:
        print(f"  [WARN] Could not load {img_path}: {e}")
        return None

    # Extract center slice if volumetric
    if raw.ndim == 3:
        center = raw.shape[0] // 2
        raw = raw[center]                       # [H, W]

    transform = TestTransform(image_size=image_size, two_views=False)

    try:
        tensor = transform(raw)                 # → torch.Tensor [C, H, W]
    except Exception as e:
        print(f"  [WARN] Transform failed for {img_path}: {e}")
        return None

    # Convert to displayable numpy [H, W] or [H, W, C]
    arr = tensor.numpy()
    if arr.ndim == 3:
        arr = arr.transpose(1, 2, 0)           # [C, H, W] → [H, W, C]
        if arr.shape[-1] == 1:
            arr = arr[..., 0]                  # [H, W]

    # Normalize to [0, 1] for imshow
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
    return arr

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 11 — 3×3 GRID OF SAMPLE IMAGES FOR ONE CLASS (with TestTransform)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_class_sample_grid(
    splits_dfs: dict,
    target_class: str = "healthy",
    split: str = "train",
    n_samples: int = 9,
    seed: int = 42,
    apply_transform: bool = True,
    image_size: int = 224,
):
    """
    Plot a 3×3 grid of center-slice images for a given class and split,
    optionally preprocessed with TestTransform for consistent sizing.

    Parameters
    ----------
    splits_dfs       : dict of DataFrames (from load_splits)
    target_class     : class label string, e.g. "healthy", "dme", "cnv1"
    split            : which split to sample from ("train", "val", "test")
    n_samples        : number of images to show (default 9 → 3×3 grid)
    seed             : random seed for reproducibility
    apply_transform  : if True, apply TestTransform before display
    """
    df = splits_dfs.get(split)
    if df is None:
        print(f"  [SKIP] Split '{split}' not found.")
        return

    class_df = df[df["label"].str.lower() == target_class.lower()]
    if class_df.empty:
        print(f"  [SKIP] No samples found for class '{target_class}' in split '{split}'.")
        return

    # Filter to rows with existing files
    class_df = class_df[class_df["img"].apply(lambda p: Path(p).exists())]
    if class_df.empty:
        print(f"  [SKIP] No readable image files for class '{target_class}'.")
        return

    # Sample one image per unique volume where possible
    rng = np.random.default_rng(seed)
    unique_vols = class_df[ID_COL].unique()
    if len(unique_vols) >= n_samples:
        chosen_vols = rng.choice(unique_vols, size=n_samples, replace=False)
        sampled = pd.concat(
            [class_df[class_df[ID_COL] == v].sample(1, random_state=seed)
             for v in chosen_vols],
            ignore_index=True,
        )
    else:
        sampled = class_df.sample(
            min(n_samples, len(class_df)), random_state=seed
        ).reset_index(drop=True)

    # Layout
    ncols = 3
    nrows = int(np.ceil(len(sampled) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.5, nrows * 3.2))
    axes = np.array(axes).flatten()

    color = SPLIT_COLORS.get(split, "#4C72B0")
    transform_label = "TestTransform" if apply_transform else "Raw center slice"

    for i, (_, row) in enumerate(sampled.iterrows()):
        ax = axes[i]

        if apply_transform:
            img = load_and_transform(row["img"], image_size=image_size)

            if img is None:
                # Fallback to raw if transform fails
                try:
                    raw = np.load(row["img"])["img"]
                    img = raw[raw.shape[0] // 2] if raw.ndim == 3 else raw
                    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
                except Exception:
                    ax.text(0.5, 0.5, "Load error", ha="center", va="center",
                            transform=ax.transAxes, fontsize=8, color="red")
                    ax.axis("off")
                    continue
        else:
            try:
                raw = np.load(row["img"])["img"]
                img = raw[raw.shape[0] // 2] if raw.ndim == 3 else raw
                img = (img - img.min()) / (img.max() - img.min() + 1e-6)
            except Exception as e:
                ax.text(0.5, 0.5, f"Load error:\n{e}", ha="center", va="center",
                        transform=ax.transAxes, fontsize=7, color="red")
                ax.axis("off")
                continue

        cmap = "gray" if img.ndim == 2 else None
        ax.imshow(img, cmap=cmap, aspect="equal")
        ax.set_title(
            f"Vol: {str(row[ID_COL])[:8]}…",
            fontsize=8, color="#333333", pad=4,
        )

        # Colored border matching the split color
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)

        ax.set_xticks([])
        ax.set_yticks([])

    # Hide unused axes
    for j in range(len(sampled), len(axes)):
        axes[j].axis("off")

    class_label = target_class.upper()
    fig.suptitle(
        f"Sample OCT Volumes — {class_label}  ({split.upper()} split)\n"
        f"{transform_label} · 224×224px",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    fname = f"10_sample_grid_{target_class.lower()}_{split}.png"
    _save_fig(fig, fname)
    print(f"  → Sample grid saved for class '{target_class}' ({split}): {fname}")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 12 — TIGHT IMAGE GRID (no gaps) FOR ONE CLASS — like ImageNet-style mosaic
# ═══════════════════════════════════════════════════════════════════════════════

def plot_class_mosaic(
    splits_dfs: dict,
    target_class: str = "iamd",
    split: str = "train",
    nrows: int = 6,
    ncols: int = 9,
    seed: int = 42,
    image_size: int = 224,
):
    """
    Plot a tight nrows×ncols mosaic of center-slice images for a given class,
    with no spacing between cells — ImageNet-style grid.

    Parameters
    ----------
    splits_dfs   : dict of DataFrames (from load_splits)
    target_class : class label string, e.g. "iamd", "dme", "cnv1"
    split        : which split to sample from ("train", "val", "test")
    nrows        : number of rows (default 6)
    ncols        : number of columns (default 9)
    seed         : random seed for reproducibility
    image_size   : passed to TestTransform
    """
    try:
        sys.path.insert(0, str(PROJ_ROOT))
        from src.data.augmentations import TestTransform
    except ImportError as e:
        print(f"  [SKIP] Could not import TestTransform: {e}")
        return

    n_samples = nrows * ncols

    df = splits_dfs.get(split)
    if df is None:
        print(f"  [SKIP] Split '{split}' not found.")
        return

    class_df = df[df["label"].str.lower() == target_class.lower()]
    class_df = class_df[class_df["img"].apply(lambda p: Path(p).exists())]
    if class_df.empty:
        print(f"  [SKIP] No readable files for class '{target_class}'.")
        return

    # Sample: prefer one image per unique volume
    rng = np.random.default_rng(seed)
    unique_vols = class_df[ID_COL].unique()
    if len(unique_vols) >= n_samples:
        chosen_vols = rng.choice(unique_vols, size=n_samples, replace=False)
        sampled = pd.concat(
            [class_df[class_df[ID_COL] == v].sample(1, random_state=seed)
             for v in chosen_vols],
            ignore_index=True,
        )
    else:
        # If not enough unique volumes, allow repeats
        sampled = class_df.sample(
            n_samples,
            replace=len(class_df) < n_samples,
            random_state=seed,
        ).reset_index(drop=True)

    transform = TestTransform(image_size=image_size, two_views=False)

    def load_img(img_path):
        try:
            raw = np.load(img_path)["img"]
            if raw.ndim == 3:
                raw = raw[raw.shape[0] // 2]
            tensor = transform(raw)             # [C, H, W]
            arr = tensor.numpy().transpose(1, 2, 0)   # [H, W, C]
            if arr.shape[-1] == 1:
                arr = arr[..., 0]               # [H, W]
            # Normalize to [0, 1] for display
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
            return arr
        except Exception as e:
            print(f"  [WARN] Failed to load {img_path}: {e}")
            return np.zeros((image_size, image_size))  # black placeholder

    # Build canvas: stack all images into a single numpy array
    # Each image: [H, W] grayscale → replicate to [H, W, 3] for uniform stacking
    def to_rgb(arr):
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1)   # [H, W, 3]
        return arr  # already [H, W, 3]

    rows_imgs = []
    for r in range(nrows):
        row_imgs = []
        for c in range(ncols):
            idx = r * ncols + c
            img = load_img(sampled.iloc[idx]["img"])
            row_imgs.append(to_rgb(img))
        rows_imgs.append(np.concatenate(row_imgs, axis=1))  # stack horizontally

    canvas = np.concatenate(rows_imgs, axis=0)  # stack vertically → [nrows*H, ncols*W, 3]

    # Plot as single image — zero margins
    dpi = 150
    fig_w = canvas.shape[1] / dpi
    fig_h = canvas.shape[0] / dpi

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])            # fill entire figure
    ax.imshow(canvas, aspect="auto", interpolation="nearest")
    ax.axis("off")

    fname = f"11_mosaic_{target_class.lower()}_{split}_{nrows}x{ncols}.png"
    _save_fig(fig, fname, dpi=dpi)
    print(f"  → Mosaic saved for class '{target_class}' ({nrows}×{ncols}): {fname}")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 12 — ONE SAMPLE PER UNIQUE CLASS (dataset-wide class gallery)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_one_sample_per_class(
    splits_dfs: dict,
    dataset_name: str = "KERMANY",
    split: str = "train",
    seed: int = 42,
    apply_transform: bool = True,
    image_size: int = 224,
):
    """
    Plot a single representative image for every unique class present in the
    dataset, arranged in a near-square grid. Mirrors plot_class_sample_grid,
    but samples one image per class instead of many images of one class.

    Parameters
    ----------
    splits_dfs      : dict of DataFrames (from load_splits)
    dataset_name    : name shown in the figure title (e.g. "KERMANY", "9C")
    split           : which split to sample from ("train", "val", "test")
    seed            : random seed for reproducibility
    apply_transform : if True, apply TestTransform before display
    image_size      : passed to TestTransform
    """
    df = splits_dfs.get(split)
    if df is None:
        print(f"  [SKIP] Split '{split}' not found.")
        return

    df = df[df["img"].apply(lambda p: Path(p).exists())]
    if df.empty:
        print(f"  [SKIP] No readable image files in split '{split}'.")
        return

    # One row per unique class label, sorted for a stable, reproducible layout.
    classes = sorted(df["label"].unique())
    rng = np.random.default_rng(seed)

    rows = []
    for cls in classes:
        class_df = df[df["label"] == cls]
        # Sample from a random unique volume/patient rather than a random row,
        # so repeated slices from the same volume don't bias which image is shown.
        unique_ids = class_df[ID_COL].unique()
        chosen_id = rng.choice(unique_ids)
        row = class_df[class_df[ID_COL] == chosen_id].sample(1, random_state=seed).iloc[0]
        rows.append(row)

    n = len(rows)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 3.4))
    axes = np.array(axes).reshape(-1)

    transform_label = "TestTransform" if apply_transform else "Raw center slice"

    for i, row in enumerate(rows):
        ax = axes[i]

        if apply_transform:
            img = load_and_transform(row["img"], image_size=image_size)
            if img is None:
                try:
                    raw = np.load(row["img"])["img"]
                    img = raw[raw.shape[0] // 2] if raw.ndim == 3 else raw
                    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
                except Exception:
                    ax.text(0.5, 0.5, "Load error", ha="center", va="center",
                            transform=ax.transAxes, fontsize=8, color="red")
                    ax.axis("off")
                    continue
        else:
            try:
                raw = np.load(row["img"])["img"]
                img = raw[raw.shape[0] // 2] if raw.ndim == 3 else raw
                img = (img - img.min()) / (img.max() - img.min() + 1e-6)
            except Exception as e:
                ax.text(0.5, 0.5, f"Load error:\n{e}", ha="center", va="center",
                        transform=ax.transAxes, fontsize=7, color="red")
                ax.axis("off")
                continue

        cmap = "gray" if img.ndim == 2 else None
        ax.imshow(img, cmap=cmap, aspect="equal")

        class_id = row["label_int"] if "label_int" in row.index else "?"
        ax.set_title(f"{row['label']}\nClassID: {class_id}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide any unused axes if the class count isn't a perfect square/rectangle.
    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        f"{dataset_name} — One Sample Per Class\n",
        fontsize=14,
    )
    fig.tight_layout()

    fname = f"12_unique_classes_{split}.png"
    _save_fig(fig, fname)
    print(f"  → Unique-classes gallery saved ({n} classes, {split}): {fname}")

# ═══════════════════════════════════════════════════════════════════════════════
# SAVE HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def _save_fig(fig: plt.Figure, name: str, dpi: int = 150):
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → Plot saved: {path.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main(args):
    global PROCESSED_DIR, PRIVATE_DIR, OUTPUT_DIR, SPLIT_FILES, FULL_CSV

    # Allow overriding paths via CLI
    if args.processed_dir:
        PROCESSED_DIR = Path(args.processed_dir)
    if args.private_dir:
        PRIVATE_DIR = Path(args.private_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Dataset Analysis Script")
    print(f"  Output → {OUTPUT_DIR}")
    print(f"{'='*60}\n")

    print("[1/7] Loading data...")
    splits_dfs = load_splits()
    full_df    = load_full()

    if not splits_dfs:
        print("[ERROR] No split CSVs found. Check your --processed_dir path.")
        sys.exit(1)

    print("\n[2/7] Generating distribution plots...")
    plot_class_distribution(splits_dfs)
    plot_split_comparison(splits_dfs, full_df)
    plot_class_percentage_pie(splits_dfs)
    plot_patients_per_class(splits_dfs)
    plot_imbalance_ratio(splits_dfs)

    print("\n[3/7] Generating slice stats plots...")
    plot_global_slice_stats(splits_dfs)
    plot_slice_stats_per_class(splits_dfs)

    print("\n[4/7] Generating summary table & CSVs...")
    plot_split_summary_table(splits_dfs, full_df)
    save_class_distribution_csvs(splits_dfs, full_df)

    print("\n[5/7] Generating augmentation visualization...")
    plot_augmentation_views(splits_dfs)

    print("\n[6/7] Generating sample image grids...")
    for cls in splits_dfs["train"]["label"].unique():
        plot_class_sample_grid(
            splits_dfs,
            target_class=cls,
            split="train",
            apply_transform=True,
            image_size=224,
        )
    
    print("\n[6/7] Generating sample image grids...")
    for cls in splits_dfs["train"]["label"].unique():
        plot_class_sample_grid(
            splits_dfs,
            target_class=cls,
            split="train",
            apply_transform=True,
            image_size=224,
        )
    plot_one_sample_per_class(splits_dfs, dataset_name="KERMANY", split="train", apply_transform=True, image_size=224)
    
    print("\n[7/7] Generating class mosaics...")
    plot_class_mosaic(splits_dfs, target_class="iamd",    split="train", nrows=6, ncols=9)

    print(f"\n{'='*60}")
    print(f"  ✓ All outputs saved to: {OUTPUT_DIR}")
    print(f"{'='*60}\n")

    # List all outputs
    outputs = sorted(OUTPUT_DIR.iterdir())
    plots = [f for f in outputs if f.suffix == ".png"]
    csvs  = [f for f in outputs if f.suffix == ".csv"]
    print(f"  Plots ({len(plots)}):  " + ", ".join(p.name for p in plots))
    print(f"  CSVs  ({len(csvs)}):   " + ", ".join(c.name for c in csvs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OPTIMA Dataset Analysis Script")
    parser.add_argument(
        "--processed_dir",
        type=str,
        default=None,
        help="Path to the processed nineclasses directory containing train/val/test.csv "
             "(default: OPTIMA/processed/nineclasses/)"
    )
    parser.add_argument(
        "--private_dir",
        type=str,
        default=None,
        help="Path to the private directory containing the full CSV and analysis output "
             "(default: src/private/)"
    )
    args = parser.parse_args()
    main(args)
