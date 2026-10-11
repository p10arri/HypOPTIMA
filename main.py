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

from src.trainer import Trainer, seed_all
from src.model.builder import build_model, build_model3d
from src.losses import get_loss
from src.utils.enums import Space, TrainingMode, NineClassesLabel

@hydra.main(config_path="config", config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig):
    # Resolve Space and Training Mode
    space = Space(cfg.space.name)
    training_mode = TrainingMode(cfg.training_mode)
    stage_name = cfg.stage_name

    is_3d = True if training_mode==TrainingMode.SUPERVISED3D or training_mode==TrainingMode.CONTRASTIVE3D else False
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

    if is_3d:
        loader = NineClasses3DDatasetLoader(
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.pin_memory,
            train_transform=train_aug,
            test_transform=test_aug,
        )
    else:
        loader = NineClassesDatasetLoader(
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.pin_memory,
            train_transform=train_aug,
            test_transform=test_aug,
        )
    
    train_ds, val_ds, _ = loader.build_datasets()

    if cfg.get("fast_dev_run", False):
        logger.warning("⚠️ FAST DEV RUN: Using stratified subset")
        # Override config
        cfg.wandb.mode = "disabled"
        cfg.results_path = f"{cfg.results_path}/dev_trash"
        cfg.model_path = f"{cfg.results_path}/dev_trash/models"
        cfg.logs_path = f"{cfg.results_path}/dev_trash/logs"
        
        # Create subset
        train_ds, val_ds = loader.build_stratified_subsets(samples_per_class=2)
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
    num_classes = NineClassesLabel.num_classes()
    if is_3d:
        model = build_model3d(cfg, num_classes)
    else:
        model = build_model(cfg, num_classes)
    
    # Loss and Optimizer
    loss_fn = get_loss(cfg, training_mode=training_mode)

    optimizer = torch.optim.AdamW(
            [p for n, p in model.named_parameters() if "isp_c" not in n],
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay
        )

    # Training
    trainer = Trainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        train_loader=train_loader,
        eval_loader=val_loader,
    )

    # Run based on stage
    if cfg.stage_name == "linear_eval":
        pretrain_exp = cfg.get("experiment", cfg.experiment)
        print(f"pretrain_exp: {pretrain_exp}")
        path = f"{cfg.results_path}{pretrain_exp}/pretrain/pretrain/models/best_model.pt"
        
        trainer.linear_eval(pretrained_path=path, num_epochs=epochs)
    
    elif cfg.stage_name == "linear_eval3d":
        pretrain_exp = cfg.get("experiment", cfg.experiment)
        path = f"{cfg.results_path}{pretrain_exp}/pretrain/pretrain/models/best_model.pt"

        trainer.linear_eval3d(pretrained_path=path, num_epochs=epochs) # Pooler injected in function. CURRENTLY only VolumeMeanPooler in use
    else:
        # Standard training
        trainer.fit(epochs, is_3d=is_3d)


if __name__ == "__main__":
    main()