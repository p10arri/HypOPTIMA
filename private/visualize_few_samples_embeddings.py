import argparse
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf

from src.data.dataset_builder import NineClassesDatasetLoader
from src.data.augmentations import get_augmentations
from src.model.builder import build_model
from src.visualizer import Visualizer
from src.utils.enums import Space, NineClassesLabel

# Only the three single-geometry 2D-ViT experiments make sense here: this
# script is about comparing how each geometry places embeddings, not about
# the supervised end-to-end baseline or the Riemannian-optimizer ablation.
EXPERIMENTS_TO_VISUALIZE = {
    "EucViT": "results/EucViT_OCTHeavy_DotProduct/EucViT_OCTHeavy_DotProduct_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
    "SphViT": "results/SphViT_OCTHeavy/SphViT_OCTHeavy_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
    "HypViT": "results/HypViT_OCTHeavy/HypViT_OCTHeavy_LINEVAL_normal_LR1e-3/linear_eval/linear_eval/models/best_model.pt",
}

# Visualizer._prepare_2d_embeddings hard-codes this for Spherical/Hyperbolic;
# kept here as a named constant purely so this script's warning check stays
# in sync with that value if you change it in one place but not the other.
VISUALIZER_HARDCODED_N_NEIGHBORS = 50


def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")


def load_config(model_path: Path) -> OmegaConf:
    """Mirrors the config-discovery logic in run_evaluation."""
    stage_root = model_path.parent.parent.parent
    config_path = stage_root / ".hydra" / "config.yaml"
    if not config_path.exists():
        candidates = list(stage_root.glob("config.yaml"))
        if not candidates:
            raise FileNotFoundError(f"Could not find config.yaml near {model_path}")
        config_path = candidates[0]

    cfg = OmegaConf.load(config_path)
    try:
        OmegaConf.resolve(cfg)
    except Exception as e:
        logger.warning(f"Config resolution partially failed: {e}")
    return cfg


def get_full_embeddings(cfg, model, device, split: str = "train"):
    """Runs the model once over the full requested split ('train', 'val',
    or 'test'). We still need the full pass to know which indices belong to
    which class before subsampling -- only the *plotted* set ends up
    small."""
    _, test_aug = get_augmentations(cfg)
    loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        test_transform=test_aug,
    )
    train_loader, val_loader, test_loader = loader.build_dataloaders()

    loaders_by_split = {"train": train_loader, "val": val_loader, "test": test_loader}
    if split not in loaders_by_split:
        raise ValueError(f"split must be one of {list(loaders_by_split)}, got {split!r}")
    data_loader = loaders_by_split[split]

    all_embs, all_labels = [], []
    with torch.no_grad():
        for batch in data_loader:
            if isinstance(batch, (list, tuple)):
                images, labels = batch[0], batch[1]
            else:
                images, labels = batch["img"], batch["label"]
            if isinstance(images, list):
                images = images[0]
            images = images.to(device)

            out = model(images)
            logits = out["logits"] if isinstance(out, dict) else out
            all_embs.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    return np.concatenate(all_embs, axis=0), np.concatenate(all_labels, axis=0)


def subsample_per_class(embs: np.ndarray, labels: np.ndarray,
                        n_per_class: int = 5, seed: int = 42):
    """Deterministically selects up to n_per_class examples for every class
    present in `labels`. The result has at most n_per_class * num_classes
    points -- fewer only if a class has too few examples in the split."""
    rng = np.random.default_rng(seed)
    chosen_idx = []
    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        take = min(n_per_class, len(cls_idx))
        if take < n_per_class:
            logger.warning(f"Class {cls} only has {len(cls_idx)} "
                           f"samples in this split (< requested {n_per_class}).")
        chosen = rng.choice(cls_idx, size=take, replace=False)
        chosen_idx.extend(chosen.tolist())
    chosen_idx = np.array(chosen_idx)
    return embs[chosen_idx], labels[chosen_idx]


def run_few_sample_visualization(display_name: str, model_path: str,
                                 n_per_class: int = 5, seed: int = 42,
                                 split: str = "train",
                                 out_dir: str = "private/plots_few_samples"):
    register_custom_resolvers()
    model_path = Path(model_path)
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return

    cfg = load_config(model_path)
    device = cfg.device
    space = Space(cfg.space.name)

    num_classes = NineClassesLabel.num_classes()
    total_points = n_per_class * num_classes
    if space in (Space.SPHERICAL, Space.HYPERBOLIC) and total_points <= VISUALIZER_HARDCODED_N_NEIGHBORS:
        logger.warning(
            f"[{display_name}] Requesting {total_points} total points, but "
            f"Visualizer._prepare_2d_embeddings hard-codes "
            f"n_neighbors={VISUALIZER_HARDCODED_N_NEIGHBORS} for {space.name} "
            f"space. UMAP requires n_neighbors < n_samples, so this call is "
            f"likely to fail or produce a degenerate embedding. Increase "
            f"--n-per-class (>= {VISUALIZER_HARDCODED_N_NEIGHBORS // num_classes + 1} "
            f"for {num_classes} classes), or lower n_neighbors in Visualizer "
            f"for small-sample calls like this one."
        )

    model = build_model(cfg, num_classes)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    logger.info(f"[{display_name}] Extracting full '{split}'-split embeddings...")
    embs, labels = get_full_embeddings(cfg, model, device, split=split)

    embs_sub, labels_sub = subsample_per_class(embs, labels, n_per_class=n_per_class, seed=seed)
    logger.info(f"[{display_name}] Plotting {len(labels_sub)} points "
               f"({n_per_class}/class x {len(np.unique(labels_sub))} classes present, "
               f"split='{split}')")

    visualizer = Visualizer(
        space=space,
        hyp_c=cfg.space.get("curvature", 1.0),
        encoder_variant=cfg.model.name,
        experiment=display_name,
    )

    out_path = Path(out_dir) / display_name / f"embedding_projection_{split}_{n_per_class}_per_class.png"
    visualizer.plot_embeddings(
        embs_sub, labels_sub, path=str(out_path),
        title=f"Embedding Projection ({n_per_class} samples/class, {split} split)",
    )
    logger.success(f"[{display_name}] Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-class", type=int, default=5,
                        help="Number of samples to plot per category.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "val", "test"],
                        help="Which dataset split to draw samples from.")
    parser.add_argument("--out-dir", type=str, default="private/plots_few_samples")
    args = parser.parse_args()

    for display_name, model_path in EXPERIMENTS_TO_VISUALIZE.items():
        logger.info(f"{'='*20} {display_name} {'='*20}")
        try:
            run_few_sample_visualization(
                display_name, model_path,
                n_per_class=args.n_per_class, seed=args.seed,
                split=args.split, out_dir=args.out_dir,
            )
        except Exception as e:
            logger.exception(f"Failed {display_name}: {e}")