import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from src.data.augmentations import (
    NormalAugmentations, HeavyAugmentations, 
    OCTNormalAugmentations, OCTHeavyAugmentations
)

DATA_FOLDER = "gridsearch/results/data_plots/"
OUTPUT_FOLDER = "gridsearch/results/data_plots/"

MODELNAME_MAP = {"SupervisedE2E" : "baseline", "EucViT": "euclidean", "HypViT": "hyperbolic"}
AUG_CLASS_MAP = {
    "normal": NormalAugmentations,
    "oct_normal": OCTNormalAugmentations,
    "heavy": HeavyAugmentations,
    "oct_heavy": OCTHeavyAugmentations
}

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


def get_mapping_logic(basename):
    """
    Handles the priority matching for models and augmentations.
    """
    # Find Model
    model_display = "Unknown Model"
    for display, key in MODELNAME_MAP.items():
        if key in basename:
            model_display = display
            break
            
    # Find Augmentation: Sort keys by length (longest first) 
    # so 'oct_normal' is matched before 'normal'
    sorted_keys = sorted(AUG_CLASS_MAP.keys(), key=len, reverse=True)
    aug_key = next(k for k in sorted_keys if k in basename)
    aug_class = AUG_CLASS_MAP[aug_key]
    
    aug_display = aug_class.__name__ if hasattr(aug_class, '__name__') else str(aug_class)

    return model_display, aug_display

def plot_augmentation_distribution(csv_path, output_path):
    try:
        df = pd.read_csv(csv_path)
        basename = os.path.basename(csv_path).lower()
        model_display, aug_display = get_mapping_logic(basename)

        df_melted = df.melt(id_vars=[df.columns[0]], var_name="Augmentation", value_name="ROC_AUC")

        plt.figure(figsize=(10, 6))
        sns.set_style("whitegrid")
        sns.boxplot(data=df_melted, x="Augmentation", y="ROC_AUC", palette="Set2", showfliers=False, width=0.4)
        sns.swarmplot(data=df_melted, x="Augmentation", y="ROC_AUC", color=".25", size=7, alpha=0.7)
        
        plt.title(
            f"Augmentation Strategy Ablation for {model_display} (5-Fold CV) using \n"
            f"{aug_display}",
            fontsize=14, pad=15,
        )
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"✅ Processed: {aug_display}")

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
        df1 = pd.read_csv(csv_path_1)
        name1 = os.path.basename(csv_path_1).lower()
        model_display, aug_display1 = get_mapping_logic(name1)
        df1_melted = _melt_existing(df1, aug_display1)

        df2 = pd.read_csv(csv_path_2)
        name2 = os.path.basename(csv_path_2).lower()
        _, aug_display2 = get_mapping_logic(name2)
        df2_melted = _melt_existing(df2, aug_display2)

        combined_df = pd.concat([df1_melted, df2_melted], ignore_index=True)

        # only keep the strength levels actually present, but in the fixed order
        present = [s for s in STRENGTH_ORDER if s in combined_df["Augmentation"].unique()]
        combined_df["Augmentation"] = pd.Categorical(
            combined_df["Augmentation"], categories=present, ordered=True
        )
        combined_df = combined_df.sort_values("Augmentation")

        plt.figure(figsize=(14, 8))
        sns.set_style("whitegrid")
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
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"✅ Comparison saved: {aug_display1} vs {aug_display2}")

    except Exception as e:
        print(f"❌ Error in Comparison Plot: {e}")
        
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]

    for f in csv_files:
        plot_augmentation_distribution(os.path.join(DATA_FOLDER, f), os.path.join(OUTPUT_FOLDER, f.replace(".csv", "_plot.png")))

    path_normal = os.path.join(DATA_FOLDER, "GridSearch_Baseline_normal.csv")
    path_oct = os.path.join(DATA_FOLDER, "GridSearch_Baseline_oct_normal.csv")
    
    if os.path.exists(path_normal) and os.path.exists(path_oct):
        plot_augmentation_comparison(path_normal, path_oct, os.path.join(OUTPUT_FOLDER, "Baseline_Normal_vs_OCT_Comparison.png"))
    
    path_heavy = os.path.join(DATA_FOLDER, "GridSearch_Euclidean_heavy.csv")
    path_octheavy = os.path.join(DATA_FOLDER, "GridSearch_Euclidean_oct_heavy.csv")
    
    if os.path.exists(path_normal) and os.path.exists(path_oct):
        plot_augmentation_comparison(path_heavy, path_octheavy, os.path.join(OUTPUT_FOLDER, "Euclidean_Heavy_vs_OCTHeavy_Comparison.png"))

if __name__ == "__main__":
    main()