"""
Plot training dynamics for Experiment II (Chapter 6, pretraining embedding
norm) and Experiment III (Chapter 7, CD fine-tuning).

Reads wandb CSV exports from DATA_DIR and writes PNG figures to OUT_DIR,
using the same colourblind-safe (Okabe-Ito) palette as chap:exp1's
training-dynamics figures.

Usage:
    python plot_training_dynamics.py
"""

from pathlib import Path
from typing import Optional

import math

import matplotlib.pyplot as plt
import pandas as pd

# --------------------------------------------------------------------------
# Paths: adjust these to point at your CSV export folder / desired output.
# --------------------------------------------------------------------------
DATA_DIR = Path("private/train_dynamics/data")
OUT_DIR = Path("private/train_dynamics/plots")

# --------------------------------------------------------------------------
# Style: mirror the serif / bold-title / boxed-legend look used elsewhere
# in the thesis's training-dynamics figures.
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.title_fontsize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "0.88",
    "grid.linewidth": 0.8,
})

# Run keys -> legend label, Okabe-Ito colour, draw order.
# A key matches a CSV column if the run name in that column (the part before
# " - ") equals the key or starts with "<key>_" (see match_column).
MODEL_STYLE = {
    "EucViT_CD": {"label": "EucViT", "color": "#0072B2", "zorder": 2},
    "SphViT_CD": {"label": "SphViT", "color": "#009E73", "zorder": 1},
    "HypViT_CD": {"label": "HypViT", "color": "#D55E00", "zorder": 3},
}
MODEL_ORDER = ["EucViT_CD", "SphViT_CD", "HypViT_CD"]

# Chapter 6 (Experiment II) pretraining runs, keyed by the column names of
# exp2_train_embedding_norm_dynamics.csv.
EXP2_STYLE = {
    "HypViT":               {"label": "HypViT",        "color": "#D55E00", "zorder": 3},
    "HypViT_RegCovariance": {"label": "HypViT_RegCov", "color": "#CC79A7", "zorder": 2},
    "HypViT_RegGW":         {"label": "HypViT_RegGW",  "color": "#56B4E9", "zorder": 1},
}
EXP2_ORDER = ["HypViT", "HypViT_RegCovariance", "HypViT_RegGW"]
EXP2_EPOCHS = 300           # trainer.epochs of the pretraining runs
EXP2_C, EXP2_CLIP_R = 0.1, 2.3

# Rolling-mean window used to smooth the raw per-step logs before plotting.
# Set to 1 to disable smoothing entirely.
SMOOTH_WINDOW = 25

# --------------------------------------------------------------------------
# Step -> epoch conversion for Experiment III.
# --------------------------------------------------------------------------
# All three geometries share the same batch size and the same joint
# labeled/unlabeled iterator (sec:exp3_training), so steps-per-epoch is
# constant across runs. HypViT_CD's fine-tuning run stopped at epoch 154,
# so its own max logged step gives a shared step -> epoch conversion factor.
HYPVIT_CD_FINAL_EPOCH = 154
REFERENCE_CSV = "exp3_train_loss.csv"  # used only to derive STEPS_PER_EPOCH

STEPS_PER_EPOCH: Optional[float] = None


def _run_name(col: str) -> str:
    """Run name of a wandb CSV column: "<run> - <metric>" -> "<run>",
    or the whole header if it has no " - " (renamed columns)."""
    return col.split(" - ")[0].strip()


def _key_matches(run: str, key: str) -> bool:
    return run == key or run.startswith(key + "_")


def match_column(df: pd.DataFrame, key: str, all_keys: list) -> Optional[str]:
    """Return the column belonging to run `key`, or None.

    A column matches if its run name equals `key` or starts with "<key>_",
    so "HypViT_CD" matches "HypViT_CD_category_discovery_finetune - train/loss".
    A column is NOT assigned to `key` if a longer key in `all_keys` also
    matches it, so "HypViT" does not grab "HypViT_RegGW" when "HypViT_RegGW"
    is itself a key. wandb's "__MIN" / "__MAX" columns are skipped.
    An exact match always wins over a prefix match.
    """
    longer = [k for k in all_keys if k != key and k.startswith(key)]
    exact, prefix = None, None
    for col in df.columns:
        if col.endswith("__MIN") or col.endswith("__MAX"):
            continue
        run = _run_name(col)
        if not _key_matches(run, key):
            continue
        if any(_key_matches(run, k) for k in longer):
            continue
        if run == key:
            exact = exact or col
        else:
            prefix = prefix or col
    return exact or prefix


def _compute_steps_per_epoch(reference_csv: Path) -> float:
    """Derive steps-per-epoch from HypViT_CD's max logged step in
    `reference_csv`, given that its run stopped at HYPVIT_CD_FINAL_EPOCH.
    """
    df = pd.read_csv(reference_csv)
    df = df.rename(columns={df.columns[0]: "step"}).dropna(axis=1, how="all")
    col = match_column(df, "HypViT_CD", MODEL_ORDER)
    if col is None:
        raise ValueError(f"No HypViT_CD column found in {reference_csv}")
    max_step = df.loc[df[col].notna(), "step"].max()
    steps_per_epoch = max_step / HYPVIT_CD_FINAL_EPOCH
    print(
        f"HypViT_CD max step = {max_step:.0f} over {HYPVIT_CD_FINAL_EPOCH} "
        f"epochs -> {steps_per_epoch:.2f} steps/epoch"
    )
    return steps_per_epoch


def load_series(csv_path: Path, model_order: list = None,
                steps_per_epoch: Optional[float] = None) -> pd.DataFrame:
    """Load a wandb CSV export and return a DataFrame with an "epoch" column
    and one column per run key in `model_order` (missing runs -> column absent).
    """
    model_order = model_order if model_order is not None else MODEL_ORDER
    steps_per_epoch = steps_per_epoch if steps_per_epoch is not None else STEPS_PER_EPOCH
    if steps_per_epoch is None:
        raise RuntimeError("steps_per_epoch not set")

    df = pd.read_csv(csv_path)
    # First column is the step axis ("global_step" or "Step").
    df = df.rename(columns={df.columns[0]: "step"})
    df = df.dropna(axis=1, how="all")

    out = pd.DataFrame({"epoch": df["step"] / steps_per_epoch})
    found = []
    for key in model_order:
        col = match_column(df, key, model_order)
        if col is None:
            continue
        series = df[col]
        if SMOOTH_WINDOW > 1:
            series = series.rolling(SMOOTH_WINDOW, min_periods=1, center=True).mean()
        out[key] = series
        found.append(key)
    if not found:
        print(f"[warning] {csv_path.name}: none of {model_order} found in columns "
              f"{list(df.columns[1:])}")
    return out


def style_axis(ax, xlabel: str, ylabel: str, title: str = None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)


def add_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        title="Model / Space",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=True,
    )


def _draw(ax, data, keys, styles, yscale=1.0):
    for key in keys:
        if key not in data.columns:
            continue
        style = styles[key]
        ax.plot(data["epoch"], data[key] * yscale, color=style["color"],
                label=style["label"], linewidth=1.8, zorder=style["zorder"])


def plot_single(csv_path: Path, ylabel: str, suptitle: str, out_path: Path,
                xlabel: str = "Epoch", models: list = None, styles: dict = None,
                steps_per_epoch: Optional[float] = None, yscale: float = 1.0,
                hline: Optional[tuple] = None):
    """models:  run keys to draw (default: MODEL_ORDER).
    styles:  {run key: {"label", "color", "zorder"}} (default: MODEL_STYLE).
    yscale:  factor applied to the y values (e.g. sqrt(c) for norms).
    hline:   optional (y, text) reference line, drawn dashed.
    """
    styles = styles if styles is not None else MODEL_STYLE
    keys = models if models is not None else MODEL_ORDER
    # Match against all keys of the style set, so a subset (e.g. HypViT only)
    # still resolves prefixes correctly.
    data = load_series(csv_path, list(styles.keys()), steps_per_epoch)
    fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
    _draw(ax, data, keys, styles, yscale)
    if hline is not None:
        y, text = hline
        ax.axhline(y, color="black", linestyle="--", linewidth=1.0, zorder=0)
        ax.annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points",
                    ha="right", va="bottom", fontsize=11)
    style_axis(ax, xlabel, ylabel)
    fig.suptitle(suptitle, fontweight="bold")
    add_legend(fig, ax)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_panels(specs, suptitle: str, out_path: Path, xlabel: str = "Epoch"):
    """specs: list of (csv_path, ylabel, panel_title) laid out in a single row."""
    n = len(specs)
    fig, axes = plt.subplots(1, n, figsize=(6.0 * n, 5.0), constrained_layout=True)
    if n == 1:
        axes = [axes]
    last_ax = None
    for ax, (csv_path, ylabel, panel_title) in zip(axes, specs):
        _draw(ax, load_series(csv_path), MODEL_ORDER, MODEL_STYLE)
        style_axis(ax, xlabel, ylabel, panel_title)
        last_ax = ax
    fig.suptitle(suptitle, fontweight="bold")
    add_legend(fig, last_ax)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_grid(specs, suptitle: str, out_path: Path, ncols: int = 2,
              xlabel: str = "Epoch"):
    """specs: list of (csv_path, ylabel, panel_title) laid out in a grid."""
    n = len(specs)
    nrows = -(-n // ncols)  # ceil division
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 4.5 * nrows),
                             constrained_layout=True)
    axes = axes.flatten() if n > 1 else [axes]
    last_ax = None
    for ax, (csv_path, ylabel, panel_title) in zip(axes, specs):
        _draw(ax, load_series(csv_path), MODEL_ORDER, MODEL_STYLE)
        style_axis(ax, xlabel, ylabel, panel_title)
        last_ax = ax
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(suptitle, fontweight="bold")
    add_legend(fig, last_ax)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    """Chapter 7: CD fine-tuning dynamics."""
    global STEPS_PER_EPOCH

    data_dir = DATA_DIR
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    STEPS_PER_EPOCH = _compute_steps_per_epoch(data_dir / REFERENCE_CSV)

    # 1. Total fine-tuning loss, by geometry.
    plot_single(
        data_dir / "exp3_train_loss.csv",
        ylabel="Total loss",
        suptitle="CD Fine-Tuning Total Loss",
        out_path=out_dir / "exp3_traindyn_loss_total.png",
    )

    # 2. Angle-branch vs. distance-branch loss, side by side.
    plot_panels(
        [
            (data_dir / "exp3_train_loss_angle.csv", "Angle-branch loss", "Angle Branch"),
            (data_dir / "exp3_train_loss_distance.csv", "Distance-branch loss", "Distance Branch"),
        ],
        suptitle="CD Fine-Tuning Loss by Geometric Branch",
        out_path=out_dir / "exp3_traindyn_loss_branches.png",
    )

    # 3. Supervised vs. unsupervised term, for each branch, as a 2x2 grid.
    plot_grid(
        [
            (data_dir / "exp3_train_loss_unsup_angle.csv", "Unsup. angle loss", "Unsupervised, Angle"),
            (data_dir / "exp3_train_loss_unsup_distance.csv", "Unsup. distance loss", "Unsupervised, Distance"),
            (data_dir / "exp3_train_loss_sup_angle.csv", "Sup. angle loss", "Supervised, Angle"),
            (data_dir / "exp3_train_loss_sup_distance.csv", "Sup. distance loss", "Supervised, Distance"),
        ],
        suptitle="CD Fine-Tuning Loss by Term and Branch",
        out_path=out_dir / "exp3_traindyn_loss_components.png",
        ncols=2,
    )

    # 4. Poincare-ball conformal factor (mean), HypViT only.
    plot_single(
        data_dir / "exp3_train_conformal_factor_mean.csv",
        ylabel=r"Mean conformal factor $\lambda(x)$",
        suptitle="Poincaré Ball Conformal Factor During Fine-Tuning",
        out_path=out_dir / "exp3_traindyn_conformal_factor.png",
        xlabel="Epoch",
        models=["HypViT_CD"],
    )


def main_exp2():
    """Chapter 6: mean hyperbolic embedding norm during pretraining."""
    csv = DATA_DIR / "exp2_train_embedding_norm_dynamics.csv"
    df = pd.read_csv(csv)
    # The pretraining runs have their own steps/epoch (class-balanced batches
    # of 252, 300 epochs); do NOT reuse the Exp. 3 conversion factor.
    steps_per_epoch = df.iloc[:, 0].max() / EXP2_EPOCHS
    print(f"exp2: {df.iloc[:, 0].max():.0f} steps over {EXP2_EPOCHS} epochs "
          f"-> {steps_per_epoch:.2f} steps/epoch")

    sqrt_c = math.sqrt(EXP2_C)
    bound = math.tanh(sqrt_c * EXP2_CLIP_R)          # bound on sqrt(c)*||u||
    plot_single(
        csv,
        ylabel=r"Mean $\sqrt{c}\,\|\mathbf{u}\|_2$",
        suptitle="Hyperbolic Embedding Norm During Pretraining",
        out_path=OUT_DIR / "exp2_train_embedding_norm_dynamics.png",
        models=EXP2_ORDER,
        styles=EXP2_STYLE,
        steps_per_epoch=steps_per_epoch,
        yscale=sqrt_c,
        hline=(bound, r"clipping bound $\tanh(\sqrt{c}\,r)$"),
    )


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main_exp2()
    if (DATA_DIR / REFERENCE_CSV).exists():
        main()