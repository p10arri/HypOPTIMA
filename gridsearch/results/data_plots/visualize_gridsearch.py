import os
import re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from src.data.augmentations import (
    NormalAugmentations, HeavyAugmentations, 
    OCTNormalAugmentations, OCTHeavyAugmentations
)

DATA_FOLDER = "gridsearch/results/data_plots/"
OUTPUT_FOLDER = "gridsearch/results/data_plots/"

MODELNAME_MAP = {"SupervisedE2E" : "baseline", "EucViT": "eucvit", "HypViT": "hyperbolic"}
AUG_CLASS_MAP = {
    "normal": NormalAugmentations,
    "oct_normal": OCTNormalAugmentations,
    "heavy": HeavyAugmentations,
    "oct_heavy": OCTHeavyAugmentations
}

<<<<<<< HEAD
STRENGTH_ORDER = ["light", "medium", "strong", "heavy", "superheavy", "megaheavy"]

def _melt_existing(df, aug_display):
    """Melt only the strength columns that are actually present and have data."""
    id_col = df.columns[0]
    # candidate value columns = everything except the id column
    value_cols = [c for c in df.columns if c != id_col]
    # keep only columns that have at least one non-NaN value
    value_cols = [c for c in value_cols if df[c].notna().any()]

    melted = df.melt(
        id_vars=[id_col],
        value_vars=value_cols,
        var_name="Augmentation",
        value_name="ROC_AUC",
    )
    # drop rows where a particular cell was empty
    melted = melted.dropna(subset=["ROC_AUC"])
    melted["AugmentationType"] = aug_display
    return melted

=======
# Canonical left-to-right ordering for strength variants on the x-axis.
# Any labels not in this list (unexpected columns) are appended afterwards,
# sorted alphabetically, so nothing silently disappears from a plot.
STRENGTH_ORDER = ["light", "medium", "strong", "heavy", "superheavy", "megaheavy"]

# Canonical display names for whatever metric label appears in the CSV's first column.
# Keys here are pre-normalized (see _normalize_metric_key) to be tolerant of typos
# like 'recal@1' vs 'recall@1', underscores vs '@', casing, etc.
METRIC_DISPLAY_MAP = {
    "recal1": "Recall@1",
    "recall1": "Recall@1",
    "rocauc": "ROC AUC",
}

def _normalize_metric_key(raw_header: str) -> str:
    """
    Normalizes a CSV header into a lookup key: lowercase, strip whitespace,
    drop non-alphanumeric characters (@, _, etc.) so 'recal@1', 'recall_1',
    'RECALL@1' all collapse to the same key.
    """
    return re.sub(r"[^a-z0-9]", "", raw_header.strip().lower())

def get_augmentation_order(present_labels):
    """
    Given the set of strength-variant labels actually present in a dataframe,
    returns them ordered according to STRENGTH_ORDER, with any unrecognised
    labels appended alphabetically at the end (rather than silently dropped).
    """
    present_labels = list(present_labels)
    known = [lbl for lbl in STRENGTH_ORDER if lbl in present_labels]
    unknown = sorted(lbl for lbl in present_labels if lbl not in STRENGTH_ORDER)
    if unknown:
        print(f"⚠️ Augmentation label(s) not in STRENGTH_ORDER, appending alphabetically: {unknown}")
    return known + unknown
>>>>>>> origin/category_discovery

def get_mapping_logic(basename):
    """
    Handles the priority matching for models and augmentations.
    """
    model_display = "Unknown Model"
    for display, key in MODELNAME_MAP.items():
        if key in basename:
            model_display = display
            break

    # Sort keys by length (longest first) so 'oct_heavy'/'oct_normal' are
    # matched before the shorter 'heavy'/'normal'.
    sorted_keys = sorted(AUG_CLASS_MAP.keys(), key=len, reverse=True)
    aug_key = next(k for k in sorted_keys if k in basename)
    aug_class = AUG_CLASS_MAP[aug_key]

    aug_display = aug_class.__name__ if hasattr(aug_class, '__name__') else str(aug_class)

    return model_display, aug_display

def get_metric_info(df):
    """
    Reads the metric name straight from the CSV's first column header
    (e.g. 'recal@1', 'recall@1', 'roc_auc') rather than assuming/hardcoding it.
    Tolerant of minor spelling/punctuation variants via _normalize_metric_key.
    Returns (id_col_name, display_metric_name).
    """
    id_col = df.columns[0]
    key = _normalize_metric_key(id_col)
    display_name = METRIC_DISPLAY_MAP.get(key, id_col)  # fallback: raw header if unrecognised
    if display_name == id_col:
        print(f"⚠️ Unrecognised metric header '{id_col}' — using raw header as y-axis label. "
              f"Add it to METRIC_DISPLAY_MAP if this is a known metric.")
    return id_col, display_name

def _load_and_melt(csv_path):
    """Shared loader: reads a CSV, detects its metric, and returns the melted long-form df."""
    df = pd.read_csv(csv_path)
    basename = os.path.basename(csv_path).lower()
    model_display, aug_display = get_mapping_logic(basename)
    id_col, value_name = get_metric_info(df)
    df_melted = df.melt(id_vars=[id_col], var_name="Augmentation", value_name=value_name)
    return df_melted, model_display, aug_display, value_name

def plot_augmentation_distribution(csv_path, output_path):
    try:
        df_melted, model_display, aug_display, value_name = _load_and_melt(csv_path)
        order = get_augmentation_order(df_melted["Augmentation"].unique())

        plt.figure(figsize=(10, 6))
        sns.set_style("whitegrid")
<<<<<<< HEAD
        sns.boxplot(data=df_melted, x="Augmentation", y="ROC_AUC", palette="Set2", showfliers=False, width=0.4)
        sns.swarmplot(data=df_melted, x="Augmentation", y="ROC_AUC", color=".25", size=7, alpha=0.7)
        
        plt.title(
            f"Augmentation Strategy Ablation for {model_display} (5-Fold CV) using \n"
            f"{aug_display}",
            fontsize=14, pad=15,
        )
=======
        sns.boxplot(data=df_melted, x="Augmentation", y=value_name, order=order, palette="Set2", showfliers=False, width=0.4)
        sns.swarmplot(data=df_melted, x="Augmentation", y=value_name, order=order, color=".25", size=7, alpha=0.7)

        plt.title(f"Augmentation Strategy Ablation for {model_display} (5-Fold CV) using \n {aug_display} [{value_name}]", fontsize=14, pad=15)
        plt.ylabel(value_name)
>>>>>>> origin/category_discovery
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"✅ Processed: {aug_display} ({value_name})")

    except Exception as e:
        print(f"❌ Error in Distribution Plot ({os.path.basename(csv_path)}): {e}")

# def plot_augmentation_comparison(csv_path_1, csv_path_2, output_path):
#     try:
#         # Process File 1
#         df1 = pd.read_csv(csv_path_1)
#         name1 = os.path.basename(csv_path_1).lower()
#         model_display, aug_display1 = get_mapping_logic(name1)
#         df1_melted = df1.melt(id_vars=[df1.columns[0]], var_name="Augmentation", value_name="ROC_AUC")
#         df1_melted["AugmentationType"] = aug_display1

#         # Process File 2
#         df2 = pd.read_csv(csv_path_2)
#         name2 = os.path.basename(csv_path_2).lower()
#         _, aug_display2 = get_mapping_logic(name2)
#         df2_melted = df2.melt(id_vars=[df2.columns[0]], var_name="Augmentation", value_name="ROC_AUC")
#         df2_melted["AugmentationType"] = aug_display2

#         combined_df = pd.concat([df1_melted, df2_melted], ignore_index=True)

#         plt.figure(figsize=(14, 8))
#         sns.set_style("whitegrid")
#         sns.boxplot(data=combined_df, x="Augmentation", y="ROC_AUC", hue="AugmentationType", palette="Set2", showfliers=False, width=0.6)
#         sns.swarmplot(data=combined_df, x="Augmentation", y="ROC_AUC", hue="AugmentationType", palette='dark:.25', size=5, alpha=0.6, dodge=True, legend=False)

#         plt.title(
#             f"Comparison: {model_display} \n"
#             f"{aug_display1} vs {aug_display2}",
#             fontsize=16, pad=20,
#         )

#         plt.legend(title="Strategy", bbox_to_anchor=(1.05, 1), loc='upper left')
#         plt.tight_layout()
#         plt.savefig(output_path, dpi=300, bbox_inches='tight')
#         plt.close()
#         print(f"✅ Comparison saved: {aug_display1} vs {aug_display2}")

#     except Exception as e:
#         print(f"❌ Error in Comparison Plot: {e}")

def plot_augmentation_comparison(csv_path_1, csv_path_2, output_path):
    try:
<<<<<<< HEAD
        df1 = pd.read_csv(csv_path_1)
        name1 = os.path.basename(csv_path_1).lower()
        model_display, aug_display1 = get_mapping_logic(name1)
        df1_melted = _melt_existing(df1, aug_display1)

        df2 = pd.read_csv(csv_path_2)
        name2 = os.path.basename(csv_path_2).lower()
        _, aug_display2 = get_mapping_logic(name2)
        df2_melted = _melt_existing(df2, aug_display2)

=======
        df1_melted, model_display, aug_display1, value_name1 = _load_and_melt(csv_path_1)
        df2_melted, _, aug_display2, value_name2 = _load_and_melt(csv_path_2)

        if value_name1 != value_name2:
            raise ValueError(
                f"Cannot compare '{value_name1}' ({os.path.basename(csv_path_1)}) "
                f"against '{value_name2}' ({os.path.basename(csv_path_2)}) on the same axis."
            )
        value_name = value_name1

        df1_melted["AugmentationType"] = aug_display1
        df2_melted["AugmentationType"] = aug_display2
>>>>>>> origin/category_discovery
        combined_df = pd.concat([df1_melted, df2_melted], ignore_index=True)
        # Union of labels across BOTH files, so the shared axis reflects every
        # strength variant present in either family, in canonical order.
        order = get_augmentation_order(combined_df["Augmentation"].unique())

        # only keep the strength levels actually present, but in the fixed order
        present = [s for s in STRENGTH_ORDER if s in combined_df["Augmentation"].unique()]
        combined_df["Augmentation"] = pd.Categorical(
            combined_df["Augmentation"], categories=present, ordered=True
        )
        combined_df = combined_df.sort_values("Augmentation")

        plt.figure(figsize=(14, 8))
        sns.set_style("whitegrid")
<<<<<<< HEAD
        sns.boxplot(
            data=combined_df, x="Augmentation", y="ROC_AUC", hue="AugmentationType",
            order=present, palette="Set2", showfliers=False, width=0.6,
        )
        sns.swarmplot(
            data=combined_df, x="Augmentation", y="ROC_AUC", hue="AugmentationType",
            order=present, palette="dark:.25", size=5, alpha=0.6, dodge=True, legend=False,
        )

        nl = "\n"
        plt.title(
            f"Comparison: {model_display}{nl}{aug_display1} vs {aug_display2}",
            fontsize=16, pad=20,
        )
        plt.legend(title="Strategy", bbox_to_anchor=(1.05, 1), loc="upper left")
=======
        sns.boxplot(data=combined_df, x="Augmentation", y=value_name, order=order, hue="AugmentationType", palette="Set2", showfliers=False, width=0.6)
        sns.swarmplot(data=combined_df, x="Augmentation", y=value_name, order=order, hue="AugmentationType", palette='dark:.25', size=5, alpha=0.6, dodge=True, legend=False)

        plt.title(f"Comparison: {model_display}\n{aug_display1} vs {aug_display2}", fontsize=16, pad=20)
        plt.ylabel(value_name)
        plt.legend(title="Strategy", bbox_to_anchor=(1.05, 1), loc='upper left')
>>>>>>> origin/category_discovery
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"✅ Comparison saved: {aug_display1} vs {aug_display2} ({value_name})")

    except Exception as e:
        print(f"❌ Error in Comparison Plot: {e}")
<<<<<<< HEAD
        
=======

def plot_joint_comparison(pairs, output_path, ncols=None):
    """
    Builds a single figure with one subplot per (csv_path_1, csv_path_2) pair,
    each subplot showing its own comparison with its own metric on the y-axis
    (e.g. baseline/ROC AUC, euclidean/Recall@1).

    pairs: list of (csv_path_1, csv_path_2, subplot_title_override_or_None)
    """
    try:
        n = len(pairs)
        if n == 0:
            print("⚠️ No pairs provided for joint comparison; skipping.")
            return

        ncols = ncols or n
        nrows = (n + ncols - 1) // ncols

        sns.set_style("whitegrid")
        fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 6 * nrows), squeeze=False)
        axes_flat = axes.flatten()

        legend_handles, legend_labels = None, None

        for i, pair in enumerate(pairs):
            csv_path_1, csv_path_2 = pair[0], pair[1]
            title_override = pair[2] if len(pair) > 2 else None
            ax = axes_flat[i]

            df1_melted, model_display, aug_display1, value_name1 = _load_and_melt(csv_path_1)
            df2_melted, _, aug_display2, value_name2 = _load_and_melt(csv_path_2)

            if value_name1 != value_name2:
                raise ValueError(
                    f"Cannot compare '{value_name1}' ({os.path.basename(csv_path_1)}) "
                    f"against '{value_name2}' ({os.path.basename(csv_path_2)}) on the same axis."
                )
            value_name = value_name1

            df1_melted["AugmentationType"] = aug_display1
            df2_melted["AugmentationType"] = aug_display2
            combined_df = pd.concat([df1_melted, df2_melted], ignore_index=True)
            order = get_augmentation_order(combined_df["Augmentation"].unique())

            sns.boxplot(
                data=combined_df, x="Augmentation", y=value_name, order=order, hue="AugmentationType",
                palette="Set2", showfliers=False, width=0.6, ax=ax
            )
            sns.swarmplot(
                data=combined_df, x="Augmentation", y=value_name, order=order, hue="AugmentationType",
                palette='dark:.25', size=5, alpha=0.6, dodge=True, legend=False, ax=ax
            )

            subplot_title = title_override or f"{model_display}\n{aug_display1} vs {aug_display2} [{value_name}]"
            ax.set_title(subplot_title, fontsize=13, pad=12)
            ax.set_ylabel(value_name)
            ax.set_xlabel("Augmentation")

            handles, labels = ax.get_legend_handles_labels()
            if legend_handles is None:
                legend_handles, legend_labels = handles, labels
            if ax.get_legend() is not None:
                ax.get_legend().remove()

        for j in range(len(pairs), len(axes_flat)):
            axes_flat[j].axis("off")

        if legend_handles:
            fig.legend(
                legend_handles, legend_labels, title="Strategy",
                loc="upper center", bbox_to_anchor=(0.5, 1.04),
                ncol=len(legend_labels), frameon=True
            )

        fig.suptitle("Normal/Heavy vs OCT-Specific Augmentations Across Training Setups", fontsize=16, y=1.08)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Joint comparison saved: {output_path}")

    except Exception as e:
        print(f"❌ Error in Joint Comparison Plot: {e}")

>>>>>>> origin/category_discovery
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]

    for f in csv_files:
        plot_augmentation_distribution(
            os.path.join(DATA_FOLDER, f),
            os.path.join(OUTPUT_FOLDER, f.replace(".csv", "_plot.png"))
        )

<<<<<<< HEAD
    path_normal = os.path.join(DATA_FOLDER, "GridSearch_Baseline_normal.csv")
    path_oct = os.path.join(DATA_FOLDER, "GridSearch_Baseline_oct_normal.csv")
    
    if os.path.exists(path_normal) and os.path.exists(path_oct):
        plot_augmentation_comparison(path_normal, path_oct, os.path.join(OUTPUT_FOLDER, "Baseline_Normal_vs_OCT_Comparison.png"))
    
    path_heavy = os.path.join(DATA_FOLDER, "GridSearch_Euclidean_heavy.csv")
    path_octheavy = os.path.join(DATA_FOLDER, "GridSearch_Euclidean_oct_heavy.csv")
    
    if os.path.exists(path_normal) and os.path.exists(path_oct):
        plot_augmentation_comparison(path_heavy, path_octheavy, os.path.join(OUTPUT_FOLDER, "Euclidean_Heavy_vs_OCTHeavy_Comparison.png"))
=======
    # --- Baseline: Normal vs OCT-Normal (ROC AUC) ---
    path_baseline_normal = os.path.join(DATA_FOLDER, "GridSearch_Baseline_normal.csv")
    path_baseline_oct = os.path.join(DATA_FOLDER, "GridSearch_Baseline_oct_normal.csv")

    if os.path.exists(path_baseline_normal) and os.path.exists(path_baseline_oct):
        plot_augmentation_comparison(
            path_baseline_normal, path_baseline_oct,
            os.path.join(OUTPUT_FOLDER, "Baseline_Normal_vs_OCT_Comparison.png")
        )

    # --- Euclidean/contrastive: Heavy vs OCT-Heavy (Recall@1) ---
    path_euclidean_heavy = os.path.join(DATA_FOLDER, "GridSearch_EucViT_heavy.csv")
    path_euclidean_oct_heavy = os.path.join(DATA_FOLDER, "GridSearch_EucViT_oct_heavy.csv")

    if os.path.exists(path_euclidean_heavy) and os.path.exists(path_euclidean_oct_heavy):
        plot_augmentation_comparison(
            path_euclidean_heavy, path_euclidean_oct_heavy,
            os.path.join(OUTPUT_FOLDER, "Euclidean_Heavy_vs_OCTHeavy_Comparison.png")
        )
    else:
        print("⚠️ Skipping Euclidean Heavy vs OCTHeavy comparison: expected CSVs not found "
              f"({path_euclidean_heavy}, {path_euclidean_oct_heavy}).")

    # --- Joint figure: both setups side by side ---
    joint_pairs = []
    if os.path.exists(path_baseline_normal) and os.path.exists(path_baseline_oct):
        joint_pairs.append((path_baseline_normal, path_baseline_oct))
    if os.path.exists(path_euclidean_heavy) and os.path.exists(path_euclidean_oct_heavy):
        joint_pairs.append((path_euclidean_heavy, path_euclidean_oct_heavy))

    if joint_pairs:
        plot_joint_comparison(
            joint_pairs,
            os.path.join(OUTPUT_FOLDER, "Joint_Comparison.png")
        )
    else:
        print("⚠️ Skipping joint comparison: expected CSVs not found.")
>>>>>>> origin/category_discovery

if __name__ == "__main__":
    main()