import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid", context="talk", font_scale=0.82)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 320,
    "font.family": "serif",
    "axes.edgecolor": "0.25",
    "axes.linewidth": 1.0,
    "grid.color": "0.85",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.6,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "0.6",
})

DATA_FOLDER = "private/exp1_training_dynamics/data/"
OUTPUT_FOLDER = "private/exp1_training_dynamics/plots/"

FILES = {
    "pretrain_recall": "pretrained_recall.csv",
    "pretrain_train":  "pretrained_train.csv",
    "lineval_rocauc":  "supervised_vs_lineval_rocauc.csv",
    "lineval_train":   "supervised_vs_lineval_train.csv",
}

LABEL_COLORS = {
    "EucViT": "#0072B2",
    "SphViT": "#009E73",
    "HypViT": "#D55E00",
    "SupervisedE2E": "#555555",
}
LABEL_ORDER = ["SupervisedE2E", "EucViT", "SphViT", "HypViT"]

ROBUST_YLIM_METRICS = {"train/loss", "train/sim/diff"}

PRETRAIN_STEPS_PER_EPOCH = 10

# Used ONLY for the sparse eval/roc_auc file, where every row genuinely IS an
# eval point logged every 5 epochs (confirmed from training logs: first eval
# at 0-indexed epoch 4).
EVAL_FREQUENCY = 5
EVAL_START_OFFSET = 4

# Used for the DENSE per-step columns (train/eval/loss, train/eval/accuracy,
# train/lr) in the lineval/supervised file, where rows are logged every
# training step rather than every eval. Since we don't have a reliable
# per-step -> epoch mapping for SupervisedE2E past the point its 'Step'
# column goes blank in this export, each label's rows are instead linearly
# rescaled onto its known true training length: 300 epochs for the full
# end-to-end baseline, 100 epochs for the frozen-backbone linear-eval runs.
MAX_EPOCH_BY_LABEL = {
    "SupervisedE2E": 300,
    "EucViT": 100,
    "SphViT": 84, #early-stopping
    "HypViT": 100,
}


def _color_for(label):
    return LABEL_COLORS.get(label, "0.4")


def _ordered(labels):
    known = [l for l in LABEL_ORDER if l in labels]
    unknown = sorted(l for l in labels if l not in LABEL_ORDER)
    return known + unknown


def parse_wandb_columns(df, id_col):
    pattern = re.compile(r"^(?P<label>.+?)\s*-\s*(?P<metric>(?:train|eval)/.+)$")
    metrics = {}
    for col in df.columns:
        if col == id_col:
            continue
        if col.lower().startswith("unnamed"):
            continue
        m = pattern.match(col.strip())
        if not m:
            print(f"⚠️ Skipping unparsed column: '{col}'")
            continue
        label = m.group("label").strip()
        metric = m.group("metric").strip()
        metrics.setdefault(metric, {})[label] = col
    return metrics


def to_epoch_axis(df, step_col, steps_per_epoch, epoch_col="epoch_converted"):
    """Shared-schedule conversion for pretraining, where all labels genuinely
    share one step<->epoch mapping."""
    out = df.copy()
    out[epoch_col] = out[step_col] / steps_per_epoch
    return out, epoch_col


def rank_based_epoch(values, eval_frequency=EVAL_FREQUENCY, start_offset=EVAL_START_OFFSET):
    """For sparse, per-eval-only data (one row per eval): epoch_i = offset + freq*i."""
    sub = values.dropna()
    n = len(sub)
    epochs = start_offset + eval_frequency * np.arange(n)
    return pd.Series(epochs, index=sub.index), sub


def linear_scaled_epoch(values, max_epoch):
    """
    For dense, per-step data where the true per-step epoch mapping isn't
    reliably recoverable: rescales this label's row index linearly onto
    [0, max_epoch], so its last logged point lands at its known final epoch
    (300 for the full end-to-end baseline, 100 for linear-eval runs).
    """
    sub = values.dropna()
    n = len(sub)
    if n <= 1:
        epochs = np.zeros(n)
    else:
        epochs = np.linspace(0, max_epoch, n)
    return pd.Series(epochs, index=sub.index), sub


def smooth(series, window=25, method="mean"):
    roll = series.rolling(window=window, min_periods=1, center=True)
    return roll.median() if method == "median" else roll.mean()


def robust_ylim(smoothed_series_list, skip_frac=0.02, pad_frac=0.10):
    lo, hi = None, None
    for s in smoothed_series_list:
        n = len(s)
        if n == 0:
            continue
        skip_n = int(n * skip_frac)
        trimmed = s.iloc[skip_n:] if skip_n < n else s
        if trimmed.empty:
            continue
        s_lo, s_hi = trimmed.min(), trimmed.max()
        lo = s_lo if lo is None else min(lo, s_lo)
        hi = s_hi if hi is None else max(hi, s_hi)
    if lo is None or hi is None:
        return None
    span = hi - lo
    pad = span * pad_frac if span > 0 else abs(hi) * 0.1 + 1e-6
    return (lo - pad, hi + pad)


def plot_multiline(df, x_col, series_dict, title, ylabel, output_path,
                    xlabel="Step", raw_alpha=0.12, smooth_window=25,
                    metric_name=None, ylim=None):
    """Shared-x-axis plotting, used for pretraining."""
    fig, ax = plt.subplots(figsize=(9.5, 6))
    labels = _ordered(series_dict.keys())

    use_robust = metric_name in ROBUST_YLIM_METRICS
    smoothing_method = "median" if use_robust else "mean"

    any_plotted = False
    smoothed_traces = []
    for label in labels:
        col = series_dict[label]
        sub = df[[x_col, col]].dropna()
        if sub.empty:
            print(f"⚠️ No data for '{label}' in '{title}', skipping line.")
            continue
        color = _color_for(label)
        smoothed = smooth(sub[col], smooth_window, method=smoothing_method)
        ax.plot(sub[x_col], sub[col], color=color, alpha=raw_alpha, linewidth=0.9, zorder=1)
        ax.plot(sub[x_col], smoothed, color=color, linewidth=2.3, label=label, zorder=3)
        smoothed_traces.append(smoothed)
        any_plotted = True

    if not any_plotted:
        plt.close(fig)
        print(f"❌ No plottable data for '{title}', skipping file.")
        return

    if ylim is not None:
        ax.set_ylim(*ylim)
    elif use_robust and smoothed_traces:
        computed = robust_ylim(smoothed_traces)
        if computed is not None:
            ax.set_ylim(*computed)

    _finalize_axes(ax, title, xlabel, ylabel)
    plt.tight_layout()
    fig.savefig(output_path, dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved: {output_path}")


def plot_multiline_eval_rank_epoch(df, series_dict, title, ylabel, output_path,
                                    raw_alpha=0.25, smooth_window=1, metric_name=None):
    """For SPARSE per-eval-only data (e.g. eval/roc_auc): one row per eval,
    epoch derived via rank_based_epoch()."""
    fig, ax = plt.subplots(figsize=(9.5, 6))
    labels = _ordered(series_dict.keys())
    any_plotted = False
    for label in labels:
        col = series_dict[label]
        epochs, values = rank_based_epoch(df[col])
        if values.empty:
            print(f"⚠️ No data for '{label}' in '{title}', skipping line.")
            continue
        color = _color_for(label)
        smoothed = smooth(values.reset_index(drop=True), smooth_window)
        ax.plot(epochs.values, values.values, color=color, alpha=raw_alpha, linewidth=0.9, zorder=1)
        ax.plot(epochs.values, smoothed.values, color=color, linewidth=2.3, label=label, zorder=3)
        any_plotted = True
    if not any_plotted:
        plt.close(fig)
        print(f"❌ No plottable data for '{title}', skipping file.")
        return
    _finalize_axes(ax, title, "Epoch", ylabel)
    plt.tight_layout()
    fig.savefig(output_path, dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved: {output_path}")


def plot_multiline_scaled_epoch(df, series_dict, title, ylabel, output_path,
                                 raw_alpha=0.12, smooth_window=25,
                                 metric_name=None, ylim=None):
    """
    For DENSE per-step data (train/eval/loss, train/eval/accuracy, train/lr):
    each label's rows are linearly rescaled onto its own known epoch range
    via MAX_EPOCH_BY_LABEL, so SupervisedE2E spans [0, 300] and the three
    linear-eval spaces span [0, 100] on a shared x-axis.
    """
    fig, ax = plt.subplots(figsize=(9.5, 6))
    labels = _ordered(series_dict.keys())

    use_robust = metric_name in ROBUST_YLIM_METRICS
    smoothing_method = "median" if use_robust else "mean"

    any_plotted = False
    smoothed_traces = []
    for label in labels:
        col = series_dict[label]
        max_epoch = MAX_EPOCH_BY_LABEL.get(label)
        if max_epoch is None:
            print(f"⚠️ No MAX_EPOCH_BY_LABEL entry for '{label}', skipping line in '{title}'.")
            continue
        epochs, values = linear_scaled_epoch(df[col], max_epoch)
        if values.empty:
            print(f"⚠️ No data for '{label}' in '{title}', skipping line.")
            continue
        color = _color_for(label)
        smoothed = smooth(values.reset_index(drop=True), smooth_window, method=smoothing_method)
        ax.plot(epochs.values, values.values, color=color, alpha=raw_alpha, linewidth=0.9, zorder=1)
        ax.plot(epochs.values, smoothed.values, color=color, linewidth=2.3, label=label, zorder=3)
        smoothed_traces.append(smoothed)
        any_plotted = True

    if not any_plotted:
        plt.close(fig)
        print(f"❌ No plottable data for '{title}', skipping file.")
        return

    if ylim is not None:
        ax.set_ylim(*ylim)
    elif use_robust and smoothed_traces:
        computed = robust_ylim(smoothed_traces)
        if computed is not None:
            ax.set_ylim(*computed)

    _finalize_axes(ax, title, "Epoch", ylabel)
    plt.tight_layout()
    fig.savefig(output_path, dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved: {output_path}")


def _finalize_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=15, pad=14, weight="bold")
    ax.set_xlabel(xlabel, fontsize=12.5)
    ax.set_ylabel(ylabel, fontsize=12.5)
    ax.tick_params(labelsize=11)
    sns.despine(ax=ax, offset=6)
    ax.legend(title="Model / Space", loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=10.5, title_fontsize=11.5, borderaxespad=0.0)


def plot_pretrain_recall(path, output_path):
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for label in _ordered([c for c in df.columns if c != "epoch"]):
        sub = df[["epoch", label]].dropna()
        if sub.empty:
            continue
        ax.plot(sub["epoch"], sub[label], color=_color_for(label),
                linewidth=2.3, marker="o", markersize=3.2, label=label, zorder=3)
    ax.set_title("Contrastive Pretraining\nValidation Recall@1",
                 fontsize=15, pad=14, weight="bold")
    ax.set_xlabel("Epoch", fontsize=12.5)
    ax.set_ylabel("Recall@1", fontsize=12.5)
    ax.tick_params(labelsize=11)
    sns.despine(ax=ax, offset=6)
    ax.legend(title="Space", loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=10.5, title_fontsize=11.5, borderaxespad=0.0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved: {output_path}")


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    df_pretrain_recall = pd.read_csv(os.path.join(DATA_FOLDER, FILES["pretrain_recall"]))
    df_pretrain_train = pd.read_csv(os.path.join(DATA_FOLDER, FILES["pretrain_train"]))
    df_lineval_rocauc = pd.read_csv(os.path.join(DATA_FOLDER, FILES["lineval_rocauc"]))
    df_lineval_train = pd.read_csv(os.path.join(DATA_FOLDER, FILES["lineval_train"]))

    # --- 1. Pretraining: validation Recall@1 vs epoch ---
    plot_pretrain_recall(
        os.path.join(DATA_FOLDER, FILES["pretrain_recall"]),
        os.path.join(OUTPUT_FOLDER, "pretrain_recall1.png"),
    )

    pretrain_metrics = parse_wandb_columns(df_pretrain_train, id_col="global_step")
    lineval_metrics = parse_wandb_columns(df_lineval_train, id_col="Step")

    df_pretrain_train_ep, pretrain_x_col = to_epoch_axis(
        df_pretrain_train, "global_step", PRETRAIN_STEPS_PER_EPOCH
    )

    # --- 2. Pretraining: train loss ---
    if "train/loss" in pretrain_metrics:
        plot_multiline(
            df_pretrain_train_ep, pretrain_x_col, pretrain_metrics["train/loss"],
            title="Contrastive Pretraining\nTraining Loss",
            ylabel="Pairwise CE Loss", xlabel="Epoch",
            output_path=os.path.join(OUTPUT_FOLDER, "pretrain_train_loss.png"),
            metric_name="train/loss", ylim=(0, 12),
        )

    # --- 3. Pretraining: train sim/diff ---
    if "train/sim/diff" in pretrain_metrics:
        plot_multiline(
            df_pretrain_train_ep, pretrain_x_col, pretrain_metrics["train/sim/diff"],
            title="Contrastive Pretraining\nPositive/Negative Similarity Gap",
            ylabel="Similarity Gap (τ-scaled logits)", xlabel="Epoch",
            output_path=os.path.join(OUTPUT_FOLDER, "pretrain_sim_diff.png"),
            metric_name="train/sim/diff", ylim=(0, 10),
        )

    # --- 4. LR schedule: pretraining ---
    if "train/lr" in pretrain_metrics:
        plot_multiline(
            df_pretrain_train_ep, pretrain_x_col, pretrain_metrics["train/lr"],
            title="Contrastive Pretraining\nLearning Rate Schedule",
            ylabel="Learning Rate", xlabel="Epoch",
            output_path=os.path.join(OUTPUT_FOLDER, "pretrain_lr_schedule.png"),
            raw_alpha=0.6, smooth_window=1,
        )

    # --- 5. Supervised/Lineval: validation ROC AUC (sparse, one row per eval) ---
    rocauc_metrics = parse_wandb_columns(df_lineval_rocauc, id_col="Step")
    if rocauc_metrics:
        metric_name = next(iter(rocauc_metrics))
        plot_multiline_eval_rank_epoch(
            df_lineval_rocauc, rocauc_metrics[metric_name],
            title="Supervised Baseline & Linear Evaluation\nValidation ROC AUC",
            ylabel="ROC AUC",
            output_path=os.path.join(OUTPUT_FOLDER, "lineval_val_rocauc.png"),
            raw_alpha=0.25, smooth_window=1,
        )

    # --- 6. Supervised/Lineval: train eval loss (dense, linearly rescaled epoch) ---
    if "train/eval/loss" in lineval_metrics:
        plot_multiline_scaled_epoch(
            df_lineval_train, lineval_metrics["train/eval/loss"],
            title="Supervised Baseline & Linear Evaluation\nTraining Eval Loss",
            ylabel="Loss",
            output_path=os.path.join(OUTPUT_FOLDER, "lineval_train_eval_loss.png"),
            metric_name="train/eval/loss",
        )

    # --- 7. Supervised/Lineval: train eval accuracy (dense, linearly rescaled epoch) ---
    if "train/eval/accuracy" in lineval_metrics:
        plot_multiline_scaled_epoch(
            df_lineval_train, lineval_metrics["train/eval/accuracy"],
            title="Supervised Baseline & Linear Evaluation\nTraining Eval Accuracy",
            ylabel="Accuracy",
            output_path=os.path.join(OUTPUT_FOLDER, "lineval_train_eval_accuracy.png"),
        )

    # --- 8. LR schedule: supervised/lineval (dense, linearly rescaled epoch) ---
    if "train/lr" in lineval_metrics:
        plot_multiline_scaled_epoch(
            df_lineval_train, lineval_metrics["train/lr"],
            title="Supervised Baseline & Linear Evaluation\nLearning Rate Schedule",
            ylabel="Learning Rate",
            output_path=os.path.join(OUTPUT_FOLDER, "lineval_lr_schedule.png"),
            raw_alpha=0.6, smooth_window=1,
        )


if __name__ == "__main__":
    main()