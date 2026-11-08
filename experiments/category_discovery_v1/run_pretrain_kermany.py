import os
import hydra
from hydra.core.hydra_config import HydraConfig

from omegaconf import DictConfig, OmegaConf
from loguru import logger
import torch
import geoopt

from src.data.dataset_builder import NineClassesDatasetLoader, NineClasses3DDatasetLoader
from src.data.augmentations import get_augmentations
from src.data.sampler import SamplerFactory

from src.model.builder import build_model
from src.losses import get_loss
from src.utils.enums import Space, TrainingMode, KermanyLabel
from  experiments.category_discovery_v1.src.cd_trainer import CategoryDiscoveryTrainer, seed_all
from experiments.category_discovery_v1.src.kermany_dataset_builder import KermanyDatasetLoader
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@hydra.main(config_path=str(PROJECT_ROOT / "config"), config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig):
    # Resolve Space and Training Mode
    space = Space(cfg.space.name)
    training_mode = TrainingMode(cfg.training_mode)
    stage_name = cfg.stage_name

    # Setup Logging
    os.makedirs(cfg.logs_path, exist_ok=True)
    log_path = os.path.join(cfg.logs_path, "runtime.log")

    # Remove default handler if necessary and add file logger
    logger.add(log_path, rotation="500 MB", backtrace=True, diagnose=True)
    
    seed_all(cfg.seed)
    
    logger.info(f"🚀 Experiment: {cfg.experiment}")
    logger.info(f" Stage: {stage_name} | Mode: {training_mode.name} | Space: {space.value}")

    # Data & Augmentation setup
    train_aug, test_aug = get_augmentations(cfg)

    loader = KermanyDatasetLoader(batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        train_transform=train_aug,
        test_transform=test_aug,
        exclude_cnv=True,
        normal_fraction=0.5,
        seed=cfg.seed,
        remap_to_contiguous=True,
        split_fraction=0.5, # 50% per class
        split_half="first", # pretraining -> first half of every class
        )
    
    train_ds, val_ds, _ = loader.build_datasets()

    if cfg.get("fast_dev_run", False):
        logger.warning("⚠️ FAST DEV RUN: Using stratified subset")
        # Override config
        cfg.wandb.mode = "disabled"
        cfg.results_path = f"{cfg.results_path}/dev_trash"
        cfg.model_path = f"{cfg.results_path}/dev_trash/models"
        cfg.logs_path = f"{cfg.results_path}/dev_trash/logs"
        cfg.trainer.eval_frequency = 1
        cfg.trainer.early_stopping_patience = None

        # Create subset
        train_ds, val_ds = loader.build_stratified_subsets(samples_per_class=2)
        loader.train_dataset = train_ds
        loader.val_dataset = val_ds
        epochs = 10
        loader.batch_size = 2
        loader.drop_last = False

        logger.info(f"Subset Stats | Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")
    else:
        epochs = cfg.trainer.epochs
  
    
    # Sampler
    sampler, batch_sampler = SamplerFactory.get_sampler(cfg, train_ds)

    train_loader, val_loader, _ = loader.build_dataloaders(
        sampler=sampler,
        batch_sampler=batch_sampler
    )

    # Model 
    model = build_model(cfg, num_classes=KermanyLabel.num_classes()-1)
    
    # Loss and Optimizer
    loss_fn = get_loss(cfg, training_mode=training_mode)

    optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=cfg.optimizer.lr, 
            weight_decay=cfg.optimizer.weight_decay
        )

    # Training
    trainer = CategoryDiscoveryTrainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        train_loader=train_loader,
        eval_loader=val_loader,
        training_mode = TrainingMode.PRETRAINING,
    )

    # Standard training
    trainer.fit(epochs)


if __name__ == "__main__":
    main()