import os
import sys
from pathlib import Path

import torch
from loguru import logger
from omegaconf import OmegaConf

from src.utils.enums import Space, UnifiedLabelMap
from experiments.category_discovery_v1.src.cd_model_builder import build_model_cd
from experiments.category_discovery_v1.src.cd_trainer import seed_all

# ==========================================
# MODELS TO INSPECT
# ==========================================
MODELS_TO_INSPECT = {
    "HypViT_CD": "results/HypViT_OCTHeavy/pretrain/pretrain/models/best_model.pt",
    "HypViT_CD_finetuned": "results/HypViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
}


def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")


def load_config_for_model(model_path: Path):
    """Locate and load the hydra config that sits alongside the checkpoint."""
    stage_root = model_path.parent.parent.parent
    config_path = stage_root / ".hydra" / "config.yaml"

    if not config_path.exists():
        logger.warning(f"Config not found at {config_path}, searching parent folder...")
        config_search = list(stage_root.glob("config.yaml"))
        if config_search:
            config_path = config_search[0]
        else:
            logger.error(f"Could not find config.yaml for model {model_path}")
            return None

    logger.info(f"Using config: {config_path}")
    cfg = OmegaConf.load(config_path)
    for _ in range(2):  # two-pass resolve for nested interpolations
        try:
            OmegaConf.resolve(cfg)
        except Exception as e:
            logger.warning(f"Resolution partially failed: {e}")
    return cfg


def count_parameters(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def inspect_model(display_name: str, model_path: Path):
    register_custom_resolvers()
    model_path = Path(model_path)

    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        return

    cfg = load_config_for_model(model_path)
    if cfg is None:
        return

    seed_all(cfg.seed)
    device = cfg.device
    space = Space(cfg.space.name)
    curvature = OmegaConf.select(cfg, "space.curvature", default=None)

    # Build architecture from config
    model = build_model_cd(cfg)

    # Load weights
    logger.info(f"[{display_name}] Loading checkpoint...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    total, trainable = count_parameters(model)

    print("\n" + "=" * 70)
    print(f"MODEL: {display_name}")
    print("=" * 70)
    print(f"Path       : {model_path}")
    print(f"Space      : {space.value}  (curvature={curvature})")
    print(f"Total params     : {total:,}")
    print(f"Trainable params : {trainable:,}")
    print("-" * 70)
    print(model)
    print("=" * 70 + "\n")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    for display_name, model_path in MODELS_TO_INSPECT.items():
        logger.info(f"{'='*20} Inspecting: {display_name} {'='*20}")
        try:
            inspect_model(display_name, Path(model_path))
        except Exception as e:
            logger.exception(f"Failed {display_name}: {e}")

    logger.info("Inspection finished.")