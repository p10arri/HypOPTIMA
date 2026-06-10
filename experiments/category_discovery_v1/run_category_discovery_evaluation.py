import os
import sys
import torch
from pathlib import Path
from loguru import logger
from omegaconf import OmegaConf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.data.augmentations import TestTransform
from src.data.dataset_builder import NineClassesDatasetLoader
from src.utils.enums import Space, UnifiedLabelMap

from src.model.builder import build_model


from experiments.category_discovery_v1.src.kermany_dataset_builder import KermanyDatasetLoader
from experiments.category_discovery_v1.src.joint_loader import OCTCategoryDiscoveryLoader
from experiments.category_discovery_v1.src.cd_evaluator import CategoryDiscoveryEvaluator
from experiments.category_discovery_v1.src.cd_visualizer import CategoryDiscoveryVisualizer
from experiments.category_discovery_v1.src.cd_trainer import seed_all
from experiments.category_discovery_v1.src.cd_model_builder import build_model_cd
# ==========================================
# CONFIGURATION DICTIONARY
# ==========================================
EXPERIMENTS_TO_EVAL = {
    "EucViT_CD": "results/EucViT_OCTHeavy_DotProduct/pretrain/pretrain/models/best_model.pt",
    "SphViT_CD": "results/SphViT_OCTHeavy/pretrain/pretrain/models/best_model.pt",
    "HypViT_CD": "results/HypViT_OCTHeavy/pretrain/pretrain/models/best_model.pt",
    "HypViT_Kermany": "results/HypViT_Kermany/pretrain/pretrain/models/best_model.pt",
    "HypSelEx_CD": "results/HypSelEx_CD/pretrain/category_discovery_selex/models/best_model_hypselex.pt",
    "EucViT_CD_finetuned": "results/EucViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
    "SphViT_CD_finetuned": "results/SphViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
    "HypViT_CD_finetuned": "results/HypViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
    "HypViT_Kermany_finetuned": "results/HypViT_Kermany/pretrain/category_discovery_finetune/models/best_model.pt",
}
TEST_FULL = False # If False only the test split is fitted

# ==========================================
# ==========================================

def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")

def run_cd_evaluation(
        display_name: str, 
        model_path: Path, 
        summary_csv_path: str = "results/evaluation_summary.csv"
    ):
    
    register_custom_resolvers()
    model_path = Path(model_path)
    
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return None

    # Find the config relative to the model path
    stage_root = model_path.parent.parent.parent
    config_path = stage_root / ".hydra" / "config.yaml"
    
    # Fallback if it's not in .hydra
    if not config_path.exists():
        logger.warning(f"Config not found at {config_path}, searching parent folder...")
        config_search = list(stage_root.glob("config.yaml"))
        if config_search:
            config_path = config_search[0]
        else:
            logger.error(f"Could not find config.yaml for model {model_path}")
            return None

    logger.info(f"[{display_name}] Using config: {config_path}")
    cfg = OmegaConf.load(config_path)
    for _ in range(2):  # two-pass resolve for nested interpolations
        try:
            OmegaConf.resolve(cfg)
        except Exception as e:
            logger.warning(f"Resolution partially failed: {e}")

    # Nest augmentations in case the config has flattened values
    if "augmentations" in cfg and "parameters" not in cfg.augmentations:
        params = {k: v for k, v in cfg.augmentations.items() if k not in ["name", "_transform_class_"]}
        aug_dict = OmegaConf.to_container(cfg.augmentations, resolve=True)
        cfg.augmentations = OmegaConf.create({
            "name": aug_dict.get("name"),
            "_transform_class_": aug_dict.get("_transform_class_"),
            "parameters": params
        })

    seed_all(cfg.seed)
    device = cfg.device
    space = Space(cfg.space.name)
    curvature = OmegaConf.select(cfg, "space.curvature", default=None)

    # Dataloader Setup
    test_aug = TestTransform(image_size=cfg.data.image_size, two_views=False)

    nineclasses_loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        train_transform=None, 
        test_transform=test_aug,
    )

    kermany_loader = KermanyDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        train_transform=None,
        test_transform=test_aug,
        seed = cfg.seed,
        exclude_cnv=False,
        normal_fraction=0.5,
        remap_to_contiguous=False,
        split_fraction=0.5, # 50% per class
        split_half="second", # only -> second half of every class
    )

    cd_loader = OCTCategoryDiscoveryLoader(
        nineclasses_builder=nineclasses_loader,
        kermany_builder=kermany_loader,
        test_transform=test_aug,              
        seed=cfg.seed
    )

    # Out-Of-Distribution testing
    eval_loader = (
        cd_loader.build_joint_test_full_loader()
        if TEST_FULL
        else cd_loader.build_joint_test_loader()
    )
    full_tag = "_FULL" if TEST_FULL else ""
    
    # Model Setup
    num_classes = UnifiedLabelMap.num_classes() 
    num_known_classes = len(UnifiedLabelMap.get_known_labels())
    model = build_model_cd(cfg)

    # Load checkpoint
    logger.info(f"[{display_name}] Loading weight matrices onto device storage space...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Frezze model just in case
    for p in model.parameters():
        p.requires_grad = False

    viz_dir = Path("results/plots_category_discovery") / display_name
    viz_dir.mkdir(parents=True, exist_ok=True)

    base_metadata = {
        "experiment_name": display_name,
        "space": cfg.space.name,
        "curvature": curvature,
        "model_path": str(model_path),
    }

    results_by_mode = {}
 
    #  Two clustering modes
    # (cluster_on_features, suffix, viz_space, raw_feature_key)
    modes = [
        (False, "",                   space,            "embeddings"),
        (True,  "_EuclideanFeatures", Space.EUCLIDEAN,  "features"),
    ]

    for cluster_on_features, suffix, viz_space, feat_key in modes:
        suffix = f"{suffix}{full_tag}"
        logger.info(f"[{display_name}] === clustering mode: "
                    f"{'EuclideanFeatures' if cluster_on_features else 'embeddings'} ===")

        evaluator = CategoryDiscoveryEvaluator(
            device=device,
            num_known_classes=num_known_classes,
            num_total_classes=num_classes,
            space=space,
            curvature=curvature,
            cluster_on_features=cluster_on_features,
        )

        # Visualizer matched to the space
        visualizer = CategoryDiscoveryVisualizer(
            space=viz_space,
            encoder_variant=cfg.model.encoder_version,
            hyp_c=curvature,
            experiment=f"{display_name}{suffix}",
            num_known_classes=num_known_classes,
        )

        with torch.no_grad():
            results = evaluator.evaluate_full_diagnostics(model=model, dataloader=eval_loader)

        # Save metrics
        metadata = {**base_metadata, "experiment_name": f"{display_name}{suffix}"}
        save_results_to_csv(results, metadata, summary_csv_path)

        # Visualization
        raw = results["raw"]
        points_np = raw[feat_key]# embeddings OR features
        labels_np = raw["labels"]
        sources = raw.get("sources", None)
        preds_km = raw["emb_predictions"]
        km_centroids = raw["emb_centroids"]
        km_centroid_labels = raw["emb_centroid_labels"]
        
        feat_norms = np.linalg.norm(raw['features'], axis=1)
        emb_norms  = np.linalg.norm(raw['embeddings'], axis=1)
        boundary = 1.0 / np.sqrt(curvature) if curvature else float("nan")

        logger.info(f"[{display_name}{suffix}] curvature c={curvature} clip_r={cfg.space.get('clip_radius', 'NA')}")
        logger.info(f"  boundary (1/sqrt(c)) = {boundary:.4f}")
        logger.info(f"  FEATURE norms : min={feat_norms.min():.3f} "
                    f"p50={np.percentile(feat_norms,50):.3f} "
                    f"p99={np.percentile(feat_norms,99):.3f} max={feat_norms.max():.3f}")
        logger.info(f"  EMBED   norms : min={emb_norms.min():.4f} "
                    f"p50={np.percentile(emb_norms,50):.4f} "
                    f"p99={np.percentile(emb_norms,99):.4f} max={emb_norms.max():.4f}")
        logger.info(f"  EMBED norm as %% of boundary: "
                    f"p50={100*np.percentile(emb_norms,50)/boundary:.2f}%% "
                    f"max={100*emb_norms.max()/boundary:.2f}%%")
        
        visualizer.plot_embeddings(
            points_np, labels_np,
            sources=sources,
            centroids_high=km_centroids,
            centroid_labels=km_centroid_labels,
            path=str(viz_dir / f"embedding_projection{suffix}.png"),
        )
        visualizer.plot_embeddings_amd_grouped(
            points_np, labels_np,
            sources=sources,
            centroids_high=km_centroids,
            centroid_labels=km_centroid_labels,
            path=str(viz_dir / f"embedding_projection_amd_grouped{suffix}.png"),
        )
        visualizer.plot_confusion_matrix_gcd(
            targets=labels_np,
            predictions=preds_km,
            path=str(viz_dir / f"matched_confusion_matrix{suffix}.png"),
        )

        results_by_mode[suffix or "embeddings"] = results

    logger.success(f"Completed evaluation for {display_name} (both modes)")
    return results_by_mode
 
 
def save_results_to_csv(results: dict, metadata: dict, output_path: str):
    row = {**metadata}
 
    row["cluster_acc_all"] = results.get("emb/eval/cluster_acc_all", 0.0)
    row["cluster_acc_old"] = results.get("emb/eval/cluster_acc_old", 0.0)
    row["cluster_acc_new"] = results.get("emb/eval/cluster_acc_new", 0.0)
    row["mean_accuracy"]   = results.get("emb/mean_accuracy", 0.0)
    row["f1_macro_all"]    = results.get("emb/f1_macro_all", 0.0)
    row["f1_macro_old"]    = results.get("emb/f1_macro_old", 0.0)
    row["f1_macro_new"]    = results.get("emb/f1_macro_new", 0.0)
    row["balanced_accuracy_all"] = results.get("emb/balanced_accuracy_all", 0.0)
    row["balanced_accuracy_old"] = results.get("emb/balanced_accuracy_old", 0.0)
    row["balanced_accuracy_new"] = results.get("emb/balanced_accuracy_new", 0.0)
 
    skip = {"raw"}
    for key, value in results.items():
        if key in skip:
            continue
        if isinstance(value, (int, float, np.number)) and key not in row:
            row[key] = value
 
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
 
    if output_path.exists():
        df = pd.read_csv(output_path)
        if row["experiment_name"] in df["experiment_name"].values:
            idx = df[df["experiment_name"] == row["experiment_name"]].index[0]
            for key, value in row.items():
                df.at[idx, key] = value
        else:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
 
    df.to_csv(output_path, index=False)
 
 
if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="INFO")
 
    csv_summary_path = "results/evaluation_category_discovery_summary.csv"
    all_exp_results = {}
 
    for display_name, model_path in EXPERIMENTS_TO_EVAL.items():
        logger.info(f"{'='*20} Starting Evaluation: {display_name} {'='*20}")
        try:
            res = run_cd_evaluation(display_name, Path(model_path), csv_summary_path)
            if res:
                all_exp_results[display_name] = res
        except Exception as e:
            logger.exception(f"Failed {display_name}: {e}")
 
    logger.info("Evaluation process finished.")
 