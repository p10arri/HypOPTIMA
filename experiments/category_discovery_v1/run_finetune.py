import os
import sys
import hydra
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from loguru import logger
import torch
import geoopt

from src.data.augmentations import NormalAugmentations, OCTHeavyAugmentations, TestTransform
from src.data.dataset_builder import NineClassesDatasetLoader
from src.utils.enums import Space, TrainingMode, UnifiedLabelMap

from experiments.category_discovery_v1.src.kermany_dataset_builder import KermanyDatasetLoader
from experiments.category_discovery_v1.src.joint_loader import OCTCategoryDiscoveryLoader
from experiments.category_discovery_v1.src.cd_losses import CategoryDiscoveryLoss
from experiments.category_discovery_v1.src.cd_model_builder import build_model_cd
from experiments.category_discovery_v1.src.cd_trainer import CategoryDiscoveryTrainer, seed_all, freeze_curvature, get_curvatures

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PRETRAIN_WEIGHTS = {
    "EucViT_CD": "results/EucViT_OCTHeavy_DotProduct/pretrain/pretrain/models/best_model.pt",
    "SphViT_CD": "results/SphViT_OCTHeavy/pretrain/pretrain/models/best_model.pt",
    "HypViT_CD": "results/HypViT_OCTHeavy/pretrain/pretrain/models/best_model.pt",
    "HypViT_Kermany": "results/HypViT_Kermany/pretrain/pretrain/models/best_model.pt",
}


def resolve_pretrain_path(cfg) -> Path:
    """
    Resolve the pretrain checkpoint to finetune from.
    Priority: cfg.model.pretrain_weights (explicit override) > PRETRAIN_WEIGHTS[cfg.experiment].
    """
    override = OmegaConf.select(cfg, "model.pretrain_weights", default=None)
    if override:
        path = Path(override)
        logger.info(f"[finetune] using cfg.model.pretrain_weights override: {path}")
    else:
        exp = cfg.experiment
        if exp not in PRETRAIN_WEIGHTS:
            raise KeyError(
                f"[finetune] no pretrain checkpoint registered for experiment='{exp}'. "
                f"Known experiments: {sorted(PRETRAIN_WEIGHTS)}. "
                f"Add an entry to PRETRAIN_WEIGHTS or set cfg.model.pretrain_weights."
            )
        path = PROJECT_ROOT / PRETRAIN_WEIGHTS[exp]
        logger.info(f"[finetune] experiment='{exp}' -> pretrain weights: {path}")
    return path

def load_pretrained_backbone_projector(model, ckpt_path: Path):
    """
    Load ONLY backbone.* and projector.* from a pretrain checkpoint into the
    CD model (classifier=None here). Returns the model.
    """
    if not ckpt_path.exists():
        raise FileNotFoundError(f"[finetune] pretrain checkpoint not found: {ckpt_path}")

    logger.info(f"[finetune] loading pretrain weights: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    # keep only backbone weights (Projector has no weights in Contrastive Learning)
    backbone_state = {k: v for k, v in state.items() if k.startswith("backbone.")}

    missing, unexpected = model.load_state_dict(backbone_state, strict=False)
    logger.info(f"[eval] loaded {len(backbone_state)} backbone tensors | "
                f"missing={len(missing)} unexpected={len(unexpected)}")
    
    if unexpected:
        logger.warning(f"[finetune] unexpected keys (ignored): {unexpected[:5]}"
                        f"{'...' if len(unexpected) > 5 else ''}")
    return model


@hydra.main(config_path=str(PROJECT_ROOT / "config"), config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig):
    cfg.stage_name = "category_discovery_finetune"

    logger.remove()
    logger.add(sys.stdout, level="INFO")

    space = Space(cfg.space.name)

    fast_dev = cfg.get("fast_dev_run", False)
    if fast_dev:
        logger.warning("⚠️ FAST DEV RUN: sandboxed paths, tiny batches, short schedule")
        cfg.wandb.mode = "disabled"
        cfg.results_path = f"{cfg.results_path}/dev_trash"
        cfg.model_path   = f"{cfg.results_path}/models"
        cfg.logs_path    = f"{cfg.results_path}/logs"
        cfg.trainer.epochs = 2
        cfg.trainer.eval_frequency = 1
        cfg.trainer.early_stopping_patience = None
        cfg.data.batch_size = 8
        cfg.data.num_workers = 0


    os.makedirs(cfg.logs_path, exist_ok=True)
    logger.add(os.path.join(cfg.logs_path, "runtime.log"),
               rotation="500 MB", backtrace=True, diagnose=True, level="INFO")

    seed_all(cfg.seed)
    logger.info(f"🚀 CD Finetune: {cfg.experiment} | Space: {space.value}")

    # Augmentations
    cfg_aug = OmegaConf.load("config/augmentations/normal.yaml")
    cfg_aug.update({"data": {"image_size": cfg.data.image_size}})
    # train_aug_labeled = NormalAugmentations(**cfg_aug.parameters, two_views=False)
    train_aug_labeled = NormalAugmentations(**cfg_aug.parameters, two_views=True)

    cfg_aug = OmegaConf.load("config/augmentations/oct_heavy.yaml")
    cfg_aug.update({"data": {"image_size": cfg.data.image_size}})
    train_aug_unlabeled = OCTHeavyAugmentations(**cfg_aug.parameters, two_views=True)

    test_aug = TestTransform(image_size=cfg.data.image_size, two_views=False)

    # Data loaders
    nineclasses_loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory, train_transform=None, test_transform=test_aug,
    )

    kermany_loader = KermanyDatasetLoader(
        batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory, train_transform=None, test_transform=test_aug,
        seed=cfg.seed, exclude_cnv=False, normal_fraction=0.5, remap_to_contiguous=False,
        split_fraction=0.5, # 50% per class
        split_half="second", # finetuning -> second half of every class
    )

    cd_loader = OCTCategoryDiscoveryLoader(
        nineclasses_builder=nineclasses_loader,
        kermany_builder=kermany_loader,
        train_transform_labeled=train_aug_labeled,
        train_transform_unlabeled=train_aug_unlabeled,
        test_transform=test_aug,
        seed=cfg.seed,
    )
    joint_train_loader = cd_loader.build_joint_train_loader()
    eval_loader = cd_loader.build_joint_val_loader()

    # Model
    model = build_model_cd(cfg)
    pretrain_path = resolve_pretrain_path(cfg)
    model = load_pretrained_backbone_projector(model, pretrain_path)

    # Partial freeze
    grad_from_block = OmegaConf.select(cfg, "model.grad_from_block", default=None)
    CategoryDiscoveryTrainer.set_backbone_finetune(model, grad_from_block)

    freeze_curvature(model)
    trainable_curv = [n for n, p in model.named_parameters() if "isp_c" in n and p.requires_grad]
    assert not trainable_curv, f"[finetune] curvature still trainable: {trainable_curv}"
    logger.info(f"[finetune] curvature at start: {get_curvatures(model)}")

    # Loss
    loss_fn = CategoryDiscoveryLoss(
        space=space,
        curvature=getattr(cfg.space, "curvature", 0.0),
        n_epochs=int(cfg.trainer.epochs),
        temperature=getattr(cfg.loss, "temperature", 1.0),
        sup_temperature=getattr(cfg.loss, "sup_temperature", 0.07),
        distance_temperature=OmegaConf.select(cfg, "loss.distance_temperature", default=None),
        distance_sup_temperature=OmegaConf.select(cfg, "loss.distance_sup_temperature", default=None),
        sup_con_weight=getattr(cfg.loss, "sup_con_weight", 0.5),
        n_views=getattr(cfg.loss, "n_views", 2),
        hyper_start_epoch=getattr(cfg.loss, "hyper_start_epoch", 0),
        hyper_end_epoch=getattr(cfg.loss, "hyper_end_epoch", int(cfg.trainer.epochs)),
        hyper_max_weight=getattr(cfg.loss, "hyper_max_weight", 1.0),
        contrast_unlabel_only=getattr(cfg.loss, "contrast_unlabel_only", False),
    )

    # Splitted optimizer over TRAINABLE params only
    backbone_params = [p for n, p in model.named_parameters()
                       if p.requires_grad and n.startswith("backbone.") and "isp_c" not in n]
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and not n.startswith("backbone.") and "isp_c" not in n]

    lr_backbone = OmegaConf.select(cfg, "optimizer.lr_backbone", default=cfg.optimizer.lr)
    lr_head = cfg.optimizer.lr
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr_backbone, "name": "backbone"})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr_head, "name": "head"})

    if not param_groups:
        raise ValueError("[finetune] no trainable parameters found — check set_backbone_finetune / grad_from_block.")

    # Same optimizer for both groups
    if getattr(cfg.optimizer, "riemannian", False):
        optimizer = geoopt.optim.RiemannianAdam(
            param_groups, weight_decay=0.0, stabilize=10)
    else:
        optimizer = torch.optim.AdamW(
            param_groups, weight_decay=cfg.optimizer.weight_decay)

    logger.info(
        f"[finetune] optimizer param groups: "
        f"backbone={len(backbone_params)} params @ lr={lr_backbone} | "
        f"head={len(head_params)} params @ lr={lr_head}"
    )

    trainer = CategoryDiscoveryTrainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        train_loader=joint_train_loader,
        eval_loader=eval_loader,
        optimizer=optimizer,
        training_mode=TrainingMode.FINETUNING,
    )

    trainer.finetune()


if __name__ == "__main__":
    main()