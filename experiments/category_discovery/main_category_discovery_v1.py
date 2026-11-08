import os
import sys
import hydra
from hydra.core.hydra_config import HydraConfig

from omegaconf import DictConfig, OmegaConf
from loguru import logger
import torch
import geoopt

from src.data.augmentations import  NormalAugmentations, OCTHeavyAugmentations, TestTransform
from src.data.dataset_builder import NineClassesDatasetLoader
from src.utils.enums import Space, UnifiedLabelMap

from experiments.category_discovery.cd_src.kermany_dataset_builder import KermanyDatasetLoader
from experiments.category_discovery.cd_src.joint_loader import OCTCategoryDiscoveryLoader
from experiments.category_discovery.cd_src.cd_losses import CategoryDiscoveryLoss
from experiments.category_discovery.cd_src.cd_model_builder import build_cd_model
from experiments.category_discovery.cd_src.cd_trainer import CategoryDiscoveryTrainer, seed_all

from functools import partial
from experiments.category_discovery.cd_src.kmeans import GeometricSemiSupKMeans
from experiments.category_discovery.selex_src.selex_model_builder import build_hypselex_model
from experiments.category_discovery.selex_src.selex_loader import HypSelExLoaderFactory
from experiments.category_discovery.selex_src.selex_losses import HypSelExLoss
from experiments.category_discovery.selex_src.selex_prototypes import HypSelExPrototypeBank
from experiments.category_discovery.selex_src.selex_trainer import HypSelExTrainer
 
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@hydra.main(config_path=str(PROJECT_ROOT / "config"), config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig):
    if OmegaConf.select(cfg, "selex", default=False):
        cfg.stage_name = "category_discovery_selex"
    else:
        cfg.stage_name = "category_discovery"

    # Remove all default loguru handlers and re-add INFO level only
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    # Experiment Setup
    space = Space(cfg.space.name)
    stage_name = cfg.stage_name
    # Setup Logging
    os.makedirs(cfg.logs_path, exist_ok=True)
    log_path = os.path.join(cfg.logs_path, "runtime.log")

    # Remove default handler if necessary and add file logger
    logger.add(log_path, rotation="500 MB", backtrace=True, diagnose=True, level="INFO")
    
    seed_all(cfg.seed)

    logger.info(f"🚀 Category-Discovery Experiment: {cfg.experiment}")
    logger.info(f" Stage: {stage_name} | Space: {space.value}")   
    
    # Augmentations
    # NormalAugmentations for labeled data
    cfg_aug = OmegaConf.load("config/augmentations/normal.yaml")
    cfg_aug.update({"data":{"image_size": cfg.data.image_size}}) # inject image_size
    aug_params = cfg_aug.parameters
    train_aug_labeled =  NormalAugmentations(**aug_params, two_views=False)

    # #  OCTHeavyAugmentations for the labeled data
    # cfg_aug = OmegaConf.load("config/augmentations/oct_heavy.yaml")
    # cfg_aug.update({"data":{"image_size": cfg.data.image_size}}) # inject image_size
    # aug_params = cfg_aug.parameters
    # train_aug_labeled =  OCTHeavyAugmentations(**aug_params, two_views=False) # 1 view
    
    # OCTHeavyAugmentations for unlabeled data
    cfg_aug = OmegaConf.load("config/augmentations/oct_heavy.yaml")
    cfg_aug.update({"data":{"image_size": cfg.data.image_size}}) # inject image_size

    aug_params = cfg_aug.parameters
    train_aug_unlabeled =  OCTHeavyAugmentations(**aug_params, two_views=True)   

    test_aug = TestTransform(image_size=cfg.data.image_size, two_views=False)


    # Data Loaders
    nineclasses_loader = NineClassesDatasetLoader(
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.pin_memory,
            train_transform=None, # raw
            test_transform=test_aug,
        )
    
    kermany_loader = KermanyDatasetLoader(
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.pin_memory,
            train_transform=None, # raw
            test_transform=test_aug,
        )
    
    # build loaders   
    cd_loader = OCTCategoryDiscoveryLoader(
        nineclasses_builder=nineclasses_loader,
        kermany_builder=kermany_loader,
        train_transform_labeled=train_aug_labeled,     # 1 view normal
        train_transform_unlabeled=train_aug_unlabeled, # 2 views heavy
        test_transform=test_aug,                       # Eval validation
        seed=cfg.seed
    )

    joint_train_loader = cd_loader.build_joint_train_loader()
    # Evaluation uses the combined single-stream loader
    eval_loader = cd_loader.build_joint_test_loader()

    # SELEX
    if bool(OmegaConf.select(cfg, "selex", default=False)):
        logger.info("[SelEx] cfg.selex=True -> running HypSelEx training path")
        
        # SelEx loader based in OCTCategoryDiscoveryLoader
        selex_factory = HypSelExLoaderFactory(
            cd_loader=cd_loader,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.pin_memory,
        )
        selex_train_loader = selex_factory.build_train_loader()
        selex_proto_loader = selex_factory.build_proto_loader()

        # Geometric model without classification head
        selex_model = build_hypselex_model(cfg)

        # Optional warm-start
        if getattr(cfg.trainer, "warm_start", False) and space == Space.HYPERBOLIC:
            pretrain_path = PROJECT_ROOT / "results/HypViT_OCTHeavy/pretrain/pretrain/models/best_model.pt"
            logger.info(f"[SelEx warm_start] loading {pretrain_path}")
            checkpoint = torch.load(pretrain_path, map_location="cpu", weights_only=False)
            state = checkpoint["model_state_dict"]
            state = {k: v for k, v in state.items() if k.startswith(("backbone.", "projector."))}
            missing, unexpected = selex_model.load_state_dict(state, strict=False)
            logger.info(f"[SelEx warm_start] missing={missing} unexpected={unexpected}")

        # Class split for KMeans / prototype hierarchy
        num_total_classes = UnifiedLabelMap.num_classes()
        known_classes = len(UnifiedLabelMap.get_known_labels()) 

        # Loss
        selex_loss = HypSelExLoss(
            space=space,
            curvature=getattr(cfg.space, "curvature", 0.05),
            n_epochs=int(cfg.trainer.epochs),
            temperature=getattr(cfg.loss, "temperature", 1.0),
            sup_con_weight=getattr(cfg.loss, "sup_con_weight", 0.35),
            unsupervised_smoothing=getattr(cfg.loss, "unsupervised_smoothing", 1.0),
            hyper_start_epoch=getattr(cfg.trainer, "hyper_start_epoch", 0),
            hyper_end_epoch=getattr(cfg.trainer, "hyper_end_epoch", int(cfg.trainer.epochs)),
            hyper_max_weight=getattr(cfg.loss, "hyper_max_weight", 1.0),
            contrast_unlabel_only=getattr(cfg.loss, "contrast_unlabel_only", False),
        )
        
        # Hierarchical semi-supervised KMeans
        semisup_cls = partial(
            GeometricSemiSupKMeans,
            space=space,
            curvature=getattr(cfg.space, "curvature", 0.05),
        )
        proto_bank = HypSelExPrototypeBank(
            semisup_kmeans_cls=semisup_cls,
            num_labeled_classes=known_classes,
            num_unlabeled_classes=num_total_classes - known_classes,
            device=torch.device(cfg.device),
            distance=getattr(cfg.trainer, "distance", "euclidean"),
            cluster_momentum=getattr(cfg.trainer, "cluster_momentum", 1.0),
            strategy=getattr(cfg.trainer, "strategy", "zero_one"),
            unbalanced=getattr(cfg.trainer, "unbalanced", False),
        )
 
        # Optimizer
        if getattr(cfg.optimizer, "riemannian", False):
            selex_optimizer = geoopt.optim.RiemannianAdam(
                selex_model.parameters(), lr=cfg.optimizer.lr, weight_decay=0.0, stabilize=10
            )
        else:
            selex_optimizer = torch.optim.AdamW(
                selex_model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay
            )

        selex_trainer = HypSelExTrainer(
            cfg=cfg,
            model=selex_model,
            loss_fn=selex_loss,
            proto_bank=proto_bank,
            train_loader=selex_train_loader,
            proto_loader=selex_proto_loader,
            eval_loader=eval_loader,
            optimizer=selex_optimizer,
            scheduler=None,
        )
        selex_trainer.fit()
        return  
    
    # Default CD
    # Model
    num_classes = UnifiedLabelMap.num_classes()   # num_classes are only for the classification head trained in labeled data (Kermany-kermany.cnv)
    model = build_cd_model(cfg, num_classes=num_classes)

    # Warm-start: Load pretrained weights from HypViT
    if getattr(cfg.model, "warm_start", False):
        if space == Space.HYPERBOLIC:
            pretrain_path = PROJECT_ROOT / "results/HypViT_OCTHeavy/pretrain/pretrain/models/best_model.pt"
            logger.info(f"[warm_start] loading {pretrain_path}")
            checkpoint = torch.load(pretrain_path, map_location="cpu", weights_only=False)

            state = checkpoint["model_state_dict"]
            # load backbone + projector (has no weights)
            state = {k: v for k, v in state.items() if k.startswith(("backbone.", "projector."))}

            missing, unexpected = model.load_state_dict(state, strict=False)
            logger.info(f"[warm_start] missing keys: {missing}")
            logger.info(f"[warm_start] unexpected keys: {unexpected}")

    # Loss and Optimizer
    loss_fn = CategoryDiscoveryLoss(
        space=space,
        curvature=getattr(cfg.space, "curvature", 0.0),
        thau=getattr(cfg.space, "thau", 0.1),
        n_epochs=int(cfg.trainer.epochs),
        lambda_sup=cfg.loss.lambda_sup,
        lambda_unsup=float(1.0 - cfg.loss.lambda_sup),
        memax_weight=getattr(cfg.loss, "memax_weight", 2.0),
        warmup_teacher_temp=getattr(cfg.loss, "warmup_teacher_temp", 0.07),
        teacher_temp=getattr(cfg.loss, "teacher_temp", 0.04),
        warmup_teacher_temp_epochs=getattr(cfg.loss, "warmup_teacher_temp_epochs", 30),
        student_temp=getattr(cfg.loss, "student_temp", 0.1),
        regularization=cfg.optimizer.regularization,
    )


    if getattr(cfg.optimizer, "riemannian", False):
        optimizer = geoopt.optim.RiemannianAdam( 
            model.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=0.0,
            stabilize=10
        )
    else:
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
        joint_train_loader=joint_train_loader,
        eval_loader=eval_loader,
    )

    trainer.fit()

if __name__ == "__main__":
    main()