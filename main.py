import hydra
from omegaconf import DictConfig, OmegaConf
from loguru import logger
import torch

from src.data.dataset_builder import NineClassesDatasetLoader
from src.data.augmentations import get_augmentations
from src.data.sampler import SamplerFactory

from src.trainer import Trainer, seed_all
from src.model.factory import get_model
from src.losses import get_loss
from src.utils.enums import (
    Space,
    ModelVariant,
    TrainingMode,
    Augmentation,
)

@hydra.main(config_path="config", config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig):
    logger.add("runtime.log", rotation="500 MB", backtrace=True, diagnose=True)
    seed_all(cfg.seed)
    logger.info(f"Starting LinearProbing-FineTuning Experiment: {cfg.experiment}")

    space = Space(cfg.space.name)
    model_variant = ModelVariant(cfg.model.name)
    aug_mode = Augmentation(cfg.augmentations.name)

    # Get training mode
    if cfg.get("simsiam", False):
        mode_str = "simsiam"
    elif space in [Space.SPHERICAL, Space.HYPERBOLIC]:
        mode_str = "contrastive"
    else:
        mode_str = "classification"

    training_mode = TrainingMode(mode_str)
    
    logger.info(f"Config: {training_mode.name} | Space: {space.value} | Model: {model_variant.value}")

    train_aug, test_aug = get_augmentations(
        aug_mode=aug_mode.value, 
        transform_size=cfg.data.image_size,
        training_mode= training_mode
    )

    loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        train_transform=train_aug,
        test_transform= test_aug,
        )
    
    train_ds, val_ds, test_ds = loader.build_datasets()
    sampler, batch_sampler = SamplerFactory.get_sampler(cfg, train_ds)

    train_loader, val_loader, test_loader = loader.build_dataloaders(
        sampler=sampler,
        batch_sampler=batch_sampler
    )

    model = get_model(cfg, training_mode=training_mode)
    loss_fn = get_loss(cfg, training_mode=training_mode)

    try:
        mode_key = training_mode.name.lower() 
        space_key = space.value 

        lr_lp = cfg.model.optimizer_params[mode_key][space_key]['lr_lp']
        lr_ft = cfg.model.optimizer_params[mode_key][space_key]['lr_ft']
        lr = cfg.model.optimizer_params[mode_key][space_key]['lr']
    except Exception:
        available_params = OmegaConf.to_container(cfg.model.optimizer_params)
        raise KeyError(f"Could not find LR for mode='{mode_key}' and space='{space_key}'")

    
    trainer = Trainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        train_loader=train_loader,
        eval_loader=val_loader
    )

    # Linear Probing (frozen pretrained backbone) + Finetuning (whole model unfrozen)
    # trainer.fit(lr_lp, lr_ft)

    # Perform the training
    logger.info("Standard Classification")
    trainer.simple_fit(lr=lr)

if __name__ == "__main__":
    main()