import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
from loguru import logger
import torch
import wandb
import os

from src.data.dataset_builder import NineClassesDatasetLoader
from src.data.augmentations import get_augmentations
from src.data.sampler import SamplerFactory

from src.trainer import Trainer, seed_all
from src.model.factory import get_model
from src.losses import get_loss
from src.utils.enums import Space, ModelVariant, TrainingMode, Augmentation

@hydra.main(config_path="config", config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig):
    # Initialize WandB for Hyperparameter Optimization
    run = wandb.init()
    
    # SAFELY merge the sweep parameters into the Hydra cfg
    with open_dict(cfg):
        for key, value in wandb.config.items():
            OmegaConf.update(cfg, key, value, merge=True)
    
    # Get encoder setup parameter package
    model_version = cfg.model.encoder.params.encoder_version

    space = Space(cfg.space.name)
    model_variant = ModelVariant(cfg.model.name)
    model_version = cfg.model.encoder.params.encoder_version
    variant = "dino" if "dino" in model_version else "vit"

    # Override the Hydra cfg object with the paired value
    with open_dict(cfg):
        cfg.model.encoder.params.encoder_variant = variant

    # Get training mode
    if cfg.get("simsiam", False):
        mode_str = "simsiam"
    elif space in [Space.SPHERICAL, Space.HYPERBOLIC]:
        mode_str = "contrastive"
    else:
        mode_str = "classification"

    training_mode = TrainingMode(mode_str)

    # Get lr
    try:
        mode_key = training_mode.name.lower() 
        space_key = space.value 
        lr = cfg.model.optimizer_params[mode_key][space_key]['lr']
    except Exception:
        available_params = OmegaConf.to_container(cfg.model.optimizer_params)
        raise KeyError(f"Could not find LR for mode='{mode_key}' and space='{space_key}'")    
        
    
    # Unique Experiment Identifier
    weight_decay = cfg.optimizer.weight_decay
    thau = cfg.space.thau
    emb_dim = cfg.model.encoder.params.emb_dim
    experiment_basename = cfg.experiment
    aug_val = cfg.augmentations if isinstance(cfg.augmentations, str) else cfg.augmentations.name
    unique_name = f"{experiment_basename}-{variant}-EmbdDIM{emb_dim}-{aug_val}_LR-{lr}_WD-{weight_decay}-Thau-{thau}_{run.id}"

    wandb.run.name = unique_name

    cfg.experiment = unique_name

    seed_all(cfg.seed)
    logger.info(f"🚀 Run Started | ID: {run.id} | Experiment: {unique_name}")
    
    
    space = Space(cfg.space.name)
    model_variant = ModelVariant(cfg.model.name)
    aug_mode = Augmentation(aug_val)

    if cfg.get("simsiam", False):
        mode_str = "simsiam"
    elif space in [Space.SPHERICAL, Space.HYPERBOLIC]:
        mode_str = "contrastive"
    else:
        mode_str = "classification"

    training_mode = TrainingMode(mode_str)
    
    train_aug, test_aug = get_augmentations(
        aug_mode=aug_mode.value, 
        transform_size=cfg.data.image_size,
        training_mode=training_mode
    )

    loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        train_transform=train_aug,
        test_transform=test_aug
    )
    
    train_ds, val_ds, _ = loader.build_datasets()
    sampler, batch_sampler = SamplerFactory.get_sampler(cfg, train_ds)

    train_loader, val_loader, _ = loader.build_dataloaders(
        sampler=sampler,
        batch_sampler=batch_sampler
    )

    model = get_model(cfg, training_mode=training_mode)
    loss_fn = get_loss(cfg, training_mode=training_mode)

    trainer = Trainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        train_loader=train_loader,
        eval_loader=val_loader
    )

    # Perform the training
    logger.info("Standard Classification")
    trainer.simple_fit(lr=lr)
    
    wandb.finish()

if __name__ == "__main__":
    main()