import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns

# ---- Global aesthetic settings ----
sns.set_theme(style="whitegrid", context="talk", font_scale=0.85)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "axes.edgecolor": "0.3",
    "axes.linewidth": 1.0,
    "grid.alpha": 0.35,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.6",
    "font.family": "serif",
})

DATA_FOLDER = "private/hyperparam_selection/data/"
OUTPUT_FOLDER = "private/hyperparam_selection/plots/"

FILE_LABEL_MAP = {
    "euclidean_lineval_LR_WD.csv": "Linear Evaluation (Euclidean)",
    "spherical_pretrain_LR_WD.csv": "Contrastive Pretraining (Spherical)",
    "hyperbolic_pretrain_LR_WD.csv": "Contrastive Pretraining (Hyperbolic)",
    "euclidean_pretrain_LR_WD.csv": "Contrastive Pretraining (Euclidean)",
}

# Linestyle cycle used to encode weight decay (color encodes learning rate instead)
LINESTYLE_CYCLE = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (1, 1))]
MARKER_CYCLE = ["o", "s", "^", "D", "P", "X"]


def parse_columns(df):
    """
    Given a wandb-exported CSV with columns like:
        'LR1e-4_WD1e-2 - eval/roc_auc'
        'LR1e-4_WD1e-2_pretrain - eval/recall@1'
    returns a dict: metric_name -> {config_label: column_name}.
    The '_pretrain' suffix is stripped since it's constant within a file.
    """
    metrics = {}
    for col in df.columns:
        if col.strip().lower() == "epoch":
            continue
        if " - " not in col:
            print(f"⚠️ Skipping column with unexpected format: '{col}'")
            continue
        config_label, metric_name = col.split(" - ", 1)
        config_label = re.sub(r"_pretrain$", "", config_label.strip())
        metric_name = metric_name.strip()
        metrics.setdefault(metric_name, {})[config_label] = col
    return metrics


def _parse_lr_wd(label):
    """Extracts (lr, wd) floats from a label like 'LR1e-4_WD1e-2'. Returns None on failure."""
    m = re.match(r"LR([0-9.eE+\-]+)_WD([0-9.eE+\-]+)$", label)
    if not m:
        return None
    try:
        return float(m.group(1)), float(m.group(2))
    except ValueError:
        return None


def sort_configs(config_labels):
    """Sorts LR/WD config labels by LR ascending, then WD ascending."""
    parsed, unparsed = [], []
    for label in config_labels:
        lr_wd = _parse_lr_wd(label)
        (unparsed if lr_wd is None else parsed).append(label if lr_wd is None else (*lr_wd, label))
    parsed.sort()
    return [label for *_, label in parsed] + sorted(unparsed)


def _fmt_sci(value):
    """Formats a float like 0.0001 -> '1e-4', 0.05 -> '5e-2', for legend labels."""
    if value == 0:
        return "0"
    exp = f"{value:.0e}"
    return exp.replace("e-0", "e-").replace("e+0", "e+")


def build_style_maps(configs):
    """
    Returns (color_map, style_map, marker_map): dicts keyed by LR / WD respectively,
    so color encodes learning rate and linestyle+marker encode weight decay.
    Configs that don't match the LR/WD naming pattern fall back to a shared
    'other' bucket rather than crashing.
    """
    lrs, wds = set(), set()
    for c in configs:
        parsed = _parse_lr_wd(c)
        if parsed:
            lrs.add(parsed[0])
            wds.add(parsed[1])

    lrs = sorted(lrs)
    wds = sorted(wds)

    palette = sns.color_palette("colorblind", n_colors=max(len(lrs), 1))
    color_map = {lr: palette[i] for i, lr in enumerate(lrs)}
    style_map = {wd: LINESTYLE_CYCLE[i % len(LINESTYLE_CYCLE)] for i, wd in enumerate(wds)}
    marker_map = {wd: MARKER_CYCLE[i % len(MARKER_CYCLE)] for i, wd in enumerate(wds)}
    return color_map, style_map, marker_map


def plot_metric(df, metric_name, config_to_col, file_label, output_path):
    configs = sort_configs(config_to_col.keys())
    color_map, style_map, marker_map = build_style_maps(configs)

    fig, ax = plt.subplots(figsize=(10, 6.5))

    any_plotted = False
    n_points_seen = 0
    for config_label in configs:
        col = config_to_col[config_label]
        series = df[["epoch", col]].dropna()
        if series.empty:
            print(f"⚠️ No data for config '{config_label}' in metric '{metric_name}', skipping line.")
            continue

        lr_wd = _parse_lr_wd(config_label)
        if lr_wd:
            lr, wd = lr_wd
            color = color_map[lr]
            linestyle = style_map[wd]
            marker = marker_map[wd]
        else:
            color, linestyle, marker = "0.4", "-", "o"

        n = len(series)
        markevery = max(n // 8, 1)  # ~8 markers per line regardless of series length

        ax.plot(
            series["epoch"], series[col],
            color=color, linestyle=linestyle, linewidth=2.0,
            marker=marker, markersize=5, markevery=markevery,
            markeredgecolor="white", markeredgewidth=0.4,
            alpha=0.9, solid_capstyle="round",
        )
        any_plotted = True
        n_points_seen += 1

    if not any_plotted:
        plt.close(fig)
        print(f"❌ No plottable data for metric '{metric_name}' in '{file_label}', skipping file.")
        return

    clean_metric = metric_name.replace("eval/", "").replace("_", " ")
    ax.set_title(f"{file_label}\n{clean_metric} vs. Epoch (Learning Rate / Weight Decay Sweep)",
                 fontsize=15, pad=14, weight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(clean_metric.capitalize(), fontsize=12)
    ax.tick_params(labelsize=10)
    sns.despine(ax=ax, offset=5, trim=False)

    # --- Two-part legend: color -> LR, linestyle/marker -> WD ---
    lrs = sorted(color_map.keys())
    wds = sorted(style_map.keys())

    lr_handles = [
        mlines.Line2D([], [], color=color_map[lr], linewidth=2.5, label=f"LR = {_fmt_sci(lr)}")
        for lr in lrs
    ]
    wd_handles = [
        mlines.Line2D([], [], color="0.25", linestyle=style_map[wd], marker=marker_map[wd],
                      markersize=6, markeredgecolor="white", markeredgewidth=0.4,
                      linewidth=2.0, label=f"WD = {_fmt_sci(wd)}")
        for wd in wds
    ]

    legend1 = ax.legend(handles=lr_handles, title="Learning Rate", loc="upper left",
                         bbox_to_anchor=(1.02, 1.0), fontsize=9, title_fontsize=10)
    ax.add_artist(legend1)
    ax.legend(handles=wd_handles, title="Weight Decay", loc="upper left",
              bbox_to_anchor=(1.02, 1.0 - (len(lrs) + 1.8) * 0.055), fontsize=9, title_fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved: {output_path}")


def process_csv(csv_path, output_folder):
    basename = os.path.basename(csv_path)
    file_label = FILE_LABEL_MAP.get(basename, basename.replace(".csv", ""))
    if basename not in FILE_LABEL_MAP:
        print(f"⚠️ '{basename}' not found in FILE_LABEL_MAP — using raw filename as title. "
              f"Add an entry to FILE_LABEL_MAP for a proper label.")

    df = pd.read_csv(csv_path)
    epoch_col = next((c for c in df.columns if c.strip().lower() == "epoch"), None)
    if epoch_col is None:
        print(f"❌ '{basename}' has no 'epoch' column, skipping.")
        return
    if epoch_col != "epoch":
        df = df.rename(columns={epoch_col: "epoch"})

    metrics = parse_columns(df)
    if not metrics:
        print(f"❌ No parseable metric columns found in '{basename}', skipping.")
        return

    file_stub = os.path.splitext(basename)[0]
    for metric_name, config_to_col in metrics.items():
        metric_stub = metric_name.replace("eval/", "").replace("/", "_").replace("@", "")
        output_path = os.path.join(output_folder, f"{file_stub}_{metric_stub}.png")
        plot_metric(df, metric_name, config_to_col, file_label, output_path)


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]
    if not csv_files:
        print(f"⚠️ No CSV files found in {DATA_FOLDER}")
        return

    for f in csv_files:
        process_csv(os.path.join(DATA_FOLDER, f), OUTPUT_FOLDER)


if __name__ == "__main__":
    main()