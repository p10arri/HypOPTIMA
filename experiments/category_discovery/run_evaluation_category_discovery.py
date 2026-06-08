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

from experiments.category_discovery.cd_src.kermany_dataset_builder import KermanyDatasetLoader
from experiments.category_discovery.cd_src.joint_loader import OCTCategoryDiscoveryLoader
from experiments.category_discovery.cd_src.cd_model_builder import build_cd_model
from experiments.category_discovery.cd_src.cd_evaluator import CategoryDiscoveryEvaluator
from experiments.category_discovery.cd_src.cd_visualizer import CategoryDiscoveryVisualizer
from experiments.category_discovery.cd_src.cd_trainer import seed_all

# ==========================================
# CONFIGURATION DICTIONARY
# ==========================================
EXPERIMENTS_TO_EVAL = {
    # "EucViT_CD": "results/EucViT_CD/pretrain/category_discovery/models/best_model.pt",
    # "SphViT_CD": "results/SphViT_CD/pretrain/category_discovery/models/best_model.pt",
    "HypViT_CD": "results/HypViT_CD/pretrain/category_discovery/models/best_model.pt",
    # "HypViT_CD_pretrainedOCTHeavy": "results/HypViT_CD_PretrainedHypViT_OCTHeavyInSupervised/pretrain/category_discovery/models/best_model.pt",
}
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
    )

    cd_loader = OCTCategoryDiscoveryLoader(
        nineclasses_builder=nineclasses_loader,
        kermany_builder=kermany_loader,
        train_transform_labeled=test_aug,    
        train_transform_unlabeled=test_aug,  
        test_transform=test_aug,              
        seed=cfg.seed
    )

    # Out-Of-Distribution testing
    eval_loader = cd_loader.build_joint_test_loader()
    
    # Model Setup
    num_classes = UnifiedLabelMap.num_classes() 
    num_known_classes = len(UnifiedLabelMap.get_known_labels())
    model = build_cd_model(cfg, num_classes=num_classes)

    # Load checkpoint
    logger.info(f"[{display_name}] Loading weight matrices onto device storage space...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Evaluator & Visualizer
    evaluator = CategoryDiscoveryEvaluator(
        device=device,
        num_known_classes=num_known_classes,
        num_total_classes=num_classes,
        space=space,
        curvature=curvature,
    )
    
    visualizer = CategoryDiscoveryVisualizer(
        space=space,
        encoder_variant=cfg.model.encoder_version,
        hyp_c=curvature,
        experiment=display_name,
        num_known_classes=num_known_classes
    )

    with torch.no_grad():
        results = evaluator.evaluate_full_diagnostics(model=model, dataloader=eval_loader)
    
    
    # Save results to CSV
    metadata = {
        "experiment_name": display_name,
        "space": cfg.space.name,
        "curvature": curvature,
        "model_path": str(model_path)
    }
    save_results_to_csv(results, metadata, summary_csv_path)
    
    # raw_embs = results["raw"]["embeddings"]
    # raw_labels = results["raw"]["labels"]
    # preds_np = results["raw"]["predictions"]
    # sources = results["raw"].get("sources", None)
    
    # embs_np = raw_embs.cpu().numpy() if isinstance(raw_embs, torch.Tensor) else raw_embs
    # labels_np = raw_labels.cpu().numpy() if isinstance(raw_labels, torch.Tensor) else raw_labels

    raw = results["raw"]
    embs_np = raw["embeddings"]
    labels_np = raw["labels"]
    sources = raw.get("sources", None)

    preds_logit = raw["predictions"]
    preds_emb   = raw.get("emb_predictions", None)

    # Visualization
    viz_dir = Path("results/plots_category_discovery") / display_name
    viz_dir.mkdir(parents=True, exist_ok=True)

    centroids, centroid_labels = visualizer.compute_true_centroids(
        embs=embs_np, labels=labels_np,
    )

    visualizer.plot_embeddings(
        embs_np,
        labels_np,
        sources=sources, 
        centroids_high=centroids,
        centroid_labels=centroid_labels,
        path=str(viz_dir / "embedding_projection.png")
        )
    
    grouped_labels_np = visualizer.map_labels_to_amd_grouped(labels_np)
    amd_centroids, amd_centroid_labels = visualizer.compute_true_centroids(
        embs=embs_np, labels=grouped_labels_np,
    )
    visualizer.plot_embeddings_amd_grouped(
        embs_np, labels_np,
        sources=sources,
        centroids_high=amd_centroids,
        centroid_labels=amd_centroid_labels,
        path=str(viz_dir / "embedding_projection_amd_grouped.png"),
    )

    visualizer.plot_confusion_matrix_gcd(
        targets=labels_np,
        predictions=preds_emb,
        path=str(viz_dir / "matched_confusion_matrix.png")
    )
    logger.success(f"Completed evaluation for {display_name}")
    return results

def save_results_to_csv(results: dict, metadata: dict, output_path: str):
    row = {**metadata}

    # ── logit branch (primary) ────────────────────────────────────────────────
    row["cluster_acc_all"] = results.get("eval/cluster_acc_all", 0.0)
    row["cluster_acc_old"] = results.get("eval/cluster_acc_old", 0.0)
    row["cluster_acc_new"] = results.get("eval/cluster_acc_new", 0.0)
    row["mean_accuracy"]   = results.get("mean_accuracy", 0.0)
    row["f1_macro_all"]    = results.get("f1_macro_all", 0.0)
    row["f1_macro_old"]    = results.get("f1_macro_old", 0.0)
    row["f1_macro_new"]    = results.get("f1_macro_new", 0.0)

    # ── embedding branch (diagnostic) ────────────────────────────────────────
    row["emb_cluster_acc_all"] = results.get("emb/eval/cluster_acc_all", 0.0)
    row["emb_cluster_acc_old"] = results.get("emb/eval/cluster_acc_old", 0.0)
    row["emb_cluster_acc_new"] = results.get("emb/eval/cluster_acc_new", 0.0)
    row["emb_f1_macro_all"]    = results.get("emb/f1_macro_all", 0.0)

    # ── sweep remaining scalar metrics (balanced_accuracy_*, etc.) ────────────
    skip = {"raw"}
    for key, value in results.items():
        if key in skip:
            continue
        if isinstance(value, (int, float, np.number)):
            if key not in row:          # don't overwrite explicit entries above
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
    all_exp_results  = {}

    for display_name, model_path in EXPERIMENTS_TO_EVAL.items():
        logger.info(f"{'='*20} Starting Evaluation: {display_name} {'='*20}")
        try:
            res = run_cd_evaluation(display_name, Path(model_path), csv_summary_path)
            if res:
                all_exp_results[display_name] = res
        except Exception as e:
            logger.exception(f"Failed {display_name}: {e}")

    logger.info("Evaluation process finished.")