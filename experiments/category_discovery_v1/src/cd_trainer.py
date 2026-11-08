from __future__ import annotations
from typing import Dict, List, Union, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
import torch.nn.functional as F


from tqdm import tqdm
from omegaconf import DictConfig, OmegaConf
import monai
import numpy as np
import math
from loguru import logger
from pathlib import Path
import wandb
import geoopt

from src.utils.enums import TrainingMode, Space, KermanyLabel
from src.evaluator import Evaluator
from experiments.category_discovery_v1.src.cd_evaluator import CategoryDiscoveryEvaluator
from src.utils.enums import UnifiedLabelMap


def seed_all(seed):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    monai.utils.set_determinism(seed=seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Set random seed to {seed}")

def freeze_curvature(module: nn.Module) -> List[str]:
    """Freeze every geoopt curvature parameter (isp_c, c = softplus(isp_c))."""
    frozen = []
    for name, p in module.named_parameters():
        if "isp_c" in name:
            p.requires_grad = False
            frozen.append(name)
    return frozen

@torch.no_grad()
def get_curvatures(module: nn.Module) -> Dict[str, float]:
    """Current curvature value(s) c = softplus(isp_c) of every manifold in the module."""
    return {
        name.replace(".isp_c", ""): F.softplus(p).item()
        for name, p in module.named_parameters()
        if "isp_c" in name
    }

class CategoryDiscoveryTrainer:
    def __init__(self, 
                cfg: DictConfig, 
                model: nn.Module,
                loss_fn: nn.Module,
                train_loader: DataLoader, 
                eval_loader: DataLoader,               
                optimizer: Optimizer = None,
                scheduler: Optional[_LRScheduler] = None,
                wandb_prefix: str="", # For CV, wandb_prefix=fold_id -> Each run logged into its respective fold_id
                training_mode: TrainingMode = TrainingMode.PRETRAINING,
                ):

        self.cfg = cfg
        seed_all(cfg.seed)
        self.device = self._setup_device()
        
        self.training_mode = TrainingMode(training_mode)
        self.training_stage = cfg.stage_name
        self.space = Space(cfg.space.name)
        self.curvature = OmegaConf.select(cfg, "space.curvature", default=0.0)

        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.gw_regularized = True if self.cfg.optimizer.regularization=="gw" else False
        self.scheduler = scheduler

        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.eval_loader = eval_loader

        self.evaluator = None
        self.cd_evaluator = None
        if training_mode == TrainingMode.PRETRAINING:
            self.evaluator = Evaluator(
                device=self.device, 
                space = self.space,
                training_mode=TrainingMode.CONTRASTIVE,
                hyp_c=self.curvature,
                k_list=cfg.get("eval_k_list", [1, 2, 4, 8, 16, 32])
            )
        else:
            num_total = UnifiedLabelMap.num_classes()
            num_known = len(UnifiedLabelMap.get_known_labels())
            old_probe_fraction = OmegaConf.select(cfg, "eval.old_probe_fraction", default=0.5)
            probe_seed = OmegaConf.select(cfg, "eval.probe_seed", default=0)
            cluster_on_features = OmegaConf.select(cfg, "eval.cluster_on_features", default=False)

            self.cd_evaluator = CategoryDiscoveryEvaluator(
                device=self.device,
                num_known_classes=num_known,
                num_total_classes=num_total,
                space=self.space,
                curvature=self.curvature if self.curvature else 0.0,
                cluster_on_features = cluster_on_features,
                old_probe_fraction=old_probe_fraction,
                probe_seed=probe_seed,
            )

 
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.monitor_mode = "max" # Accuracy and Recall are always "max"
        self.best_score = -float('inf')
        self.early_stop_counter = 0
        self.early_stopping_patience = cfg.trainer.early_stopping_patience


        # Paths
        self.resume_from = cfg.trainer.resume_from
        base_path = Path(cfg.model_path)
        self.model_save_path = base_path
        
        self.model_save_path.mkdir(parents=True, exist_ok=True)

        # Dont store models if fast_dev_run enabled # Store weitgths for finetuning
        if not cfg.get("fast_dev_run", False):
            self.model_save_path.mkdir(parents=True, exist_ok=True)
        else:
            logger.info("Fast dev run: Model saving directory creation skipped.")


        logger.info(
            f"Trainer Initialized | Mode: {self.training_mode.name} | "
            f"Space: {self.space.name} (c={self.curvature}) | "
            f"Model: {self.model.__class__.__name__}"
        )

        self.log_prefix = f"{wandb_prefix}/" if wandb_prefix and not wandb_prefix.endswith('/') else wandb_prefix
        self.wandb = False if cfg.wandb.mode== "disabled" else True
        if self.wandb:
            self._setup_wandb()
        logger.info(f"Trainer initialized for {self.training_mode.name}-{self.space.name}-{self.model.__class__.__name__.upper()}")

    def _setup_device(self):
        return torch.device(self.cfg.device)

    def _setup_wandb(self):
        self.prefix_globalstep = f"{self.log_prefix}global_step"
        self.prefix_epoch = f"{self.log_prefix}epoch_step"

        if wandb.run is not None:
            logger.info("Using existing WandB run.")
            wandb.define_metric(self.prefix_globalstep)
            wandb.define_metric(self.prefix_epoch)
            wandb.define_metric(f"{self.log_prefix}train/*", step_metric=self.prefix_globalstep)
            wandb.define_metric(f"{self.log_prefix}eval/*", step_metric=self.prefix_epoch)
            return
        
        wandb.init(
            project=self.cfg.wandb.project,
            entity=self.cfg.wandb.entity,
            name=self.cfg.wandb.run_name,
            mode=self.cfg.wandb.mode,
            notes=self.cfg.wandb.notes,
            resume=self.cfg.wandb.resume,
            config=OmegaConf.to_container(
                self.cfg,
                resolve=True,
                # throw_on_missing=True,
            ),
        ) 
        wandb.define_metric("epoch")
        wandb.define_metric(f"{self.log_prefix}train/*", step_metric=self.prefix_globalstep)
        wandb.define_metric(f"{self.log_prefix}eval/*", step_metric="epoch")

    def _move_batch_to_device(self, batch: Dict[str, torch.Tensor]):
        """Move a batch (dict, list, or tensor) to the target device."""
        if isinstance(batch, torch.Tensor):
            return batch.to(self.device)
        elif isinstance(batch, dict):
            return {k: self._move_batch_to_device(v) for k, v in batch.items()}       
        elif isinstance(batch, list): #two_views and volumes
            return [self._move_batch_to_device(v) for v in batch]

        return batch

    def adjust_learning_rate(self, epoch: int, max_epoch: int):        
        warmup_epochs = self.cfg.optimizer.warmup_epochs
        init_lr = self.cfg.optimizer.lr
        
        for param_group in self.optimizer.param_groups:
            # Handle frozen parameters (fixed lr)
            if param_group.get("fix_lr", False):
                continue

            # Save initial LR if not already saved
            init_lr = param_group.setdefault("initial_lr", param_group["lr"])
            fix_lr = param_group.get("fix_lr", False)

            # Linear warmup
            if epoch < warmup_epochs:
                lr = init_lr * (epoch + 1) / warmup_epochs
            else:
                # Cosine decay with floor
                min_lr = init_lr * 0.05 #0.001
                decay_ratio = 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup_epochs) / (max_epoch - warmup_epochs)))
                lr = min_lr + (init_lr - min_lr) * decay_ratio

            param_group["lr"] = init_lr if fix_lr else lr


    def save_checkpoint(self, current_score: float):
        self.model.eval()
 
        if self.monitor_mode == "max":
            is_best = current_score > self.best_score
        else:
            is_best = current_score < self.best_score

        if is_best:
            self.best_score = current_score
            logger.info(f"New best model found! Score: {current_score:.4f}")

        if self.cfg.get("fast_dev_run", False):
            logger.debug("Fast dev run enabled: Skipping checkpoint file generation.")
            return is_best

        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_score': self.best_score,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'config': OmegaConf.to_container(self.cfg, resolve=True)
        }

        latest_path = self.model_save_path / "latest_model.pt"
        best_path = self.model_save_path / "best_model.pt"
        torch.save(checkpoint, latest_path)
        if is_best:
            torch.save(checkpoint, best_path)

            # save file in wanbd
            if self.wandb:
                artifact_metadata = {"score": current_score, "epoch": self.current_epoch}
                clean_prefix = self.log_prefix
                if self.log_prefix != "":
                    clean_prefix = self.log_prefix.replace("/", "_")
                    artifact_metadata["fold"] = clean_prefix

                artifact = wandb.Artifact(
                name=f"{self.cfg.experiment}_{clean_prefix}best_model", 
                type="model",
                metadata= artifact_metadata
                )
                
                artifact.add_file(str(best_path))           
                wandb.log_artifact(artifact)
        
        self.model.train()
        return is_best

    def load_checkpoint(self, checkpoint_path: Path):
        if not checkpoint_path.exists():
            logger.error(f"No checkpoint found at {checkpoint_path}")
            return
        
        checkpoint = torch.load(checkpoint_path)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Restore counter
        self.current_epoch = checkpoint["epoch"] +1 # resume from next epoch
        self.global_step = checkpoint["global_step"]
        self.best_score = checkpoint["best_score"]
        
        logger.info(f"Checkpoint loaded successfully! \n Resumed from epoch {self.current_epoch}"
                    f"(Previous Best Score: {self.best_score:.4f})")
            
    def _train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        self.model.train()
        batch = self._move_batch_to_device(batch)
        
        # Unpack batch
        if isinstance(batch, (list, tuple)):
            # Standard PyTorch/MedMNIST: [data, labels]: NOTE: Valid for OCTMNIST. Need to try witn KERMANY
            images, targets = batch[0], batch[1]
        else:
            # OPTIMA format: {"img": data, "label": labels}
            images = batch['img']
            targets = batch['label']

        self.optimizer.zero_grad()

        if self.training_mode == TrainingMode.SUPERVISED:
            # images is a single Tensor
            outputs = self.model(images)['logits']
            loss, stats = self.loss_fn(outputs, targets)
            
        elif self.training_mode in (TrainingMode.CONTRASTIVE, TrainingMode.PRETRAINING):
            # images are two views of same image
            out1_dict = self.model(images[0])
            out2_dict = self.model(images[1])
            z1 = out1_dict['embeddings']
            z2 = out2_dict['embeddings']

            if self.gw_regularized:
                f1 = out1_dict['features']
                f2 = out2_dict['features']
                loss, stats = self.loss_fn(f1, f2, z1, z2)
            else:
                loss, stats = self.loss_fn(z1, z2)
            outputs = z1
                    
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.get("grad_clip", 1.0))
        self.optimizer.step()

        with torch.no_grad():
            emb_norm = torch.norm(outputs, dim=-1).mean().item()

        stats.update({
            "embedding_norm": emb_norm, 
            "grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
        })

        return loss.item(), stats

    @torch.no_grad()
    def evaluate(self) -> Tuple[float, bool]:
        if self.evaluator is None:
            raise RuntimeError("evaluate() called but pretraining Evaluator is None "
                               "(use evaluate_cd in FINETUNING mode).")
        
        eval_metrics = self.evaluator.run(
            model=self.model, 
            loader=self.eval_loader, 
            loss_fn=self.loss_fn
        )

        # Determine the primary score for checkpointing
        # Supervised -> ROC AUC | Contrastive -> Recall@1
        if self.training_mode == TrainingMode.SUPERVISED:
            score = eval_metrics.get("eval/roc_auc", 0.0)
            metric_name = "ROC AUC"
        else:
            score = eval_metrics.get("eval/recall@1", 0.0)
            metric_name = "RECALL@1"
    

        # wandb log
        if self.wandb:
            wandb_logs = {
                self.prefix_epoch: self.current_epoch,
                self.prefix_globalstep: self.global_step
            }

            for k, v in list(eval_metrics.items()):
                if "confusion_matrix" in k:
                    if "raw_y_true" in eval_metrics and "raw_y_pred" in eval_metrics:
                        wandb_logs[f"{self.log_prefix}eval/conf_mat"] = wandb.plot.confusion_matrix(
                            probs=None,
                            y_true=eval_metrics["raw_y_true"],
                            preds=eval_metrics["raw_y_pred"],
                            class_names=KermanyLabel.class_names_NoCNV(),
                        )
                    # don't log the raw cm array itself
                    continue
                if k in ("raw_y_true", "raw_y_pred"):
                    continue
                if isinstance(v, np.ndarray):
                    continue
                wandb_logs[f"{self.log_prefix}{k}"] = v

        logger.info(f"Epoch {self.current_epoch} | Eval Score ({self.training_mode.name}) {metric_name}= {score:.4f}")
        is_best = self.save_checkpoint(score)
        
        # Ensure model returns to training mode
        self.model.train()
        
        return score, is_best

    def train(self, num_epochs: int):
        if self.resume_from:
            checkpoint_path = self.model_save_path / "latest_model.pt"
            logger.info(f"Resuming training from latest model of run: {self.cfg.experiment}")

            if checkpoint_path.exists():
                self.load_checkpoint(checkpoint_path)
            else:
                logger.warning("Checkpoint not found, starting fresh")    

        start_epoch = self.current_epoch
        total_iters = (num_epochs - start_epoch) * len(self.train_loader)

        progress_bar = tqdm(
            total=total_iters, 
            desc=f"[{self.training_stage.upper()}]", 
            dynamic_ncols=True
        )

        for epoch in range(start_epoch, num_epochs):
            self.current_epoch = epoch # Sync state
            epoch_loss = 0.0

            # Sync sampler
            if hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)
            elif hasattr(self.train_loader.batch_sampler, "set_epoch"):
                self.train_loader.batch_sampler.set_epoch(epoch)

            # Lr scheduling
            if not self.scheduler:
                self.adjust_learning_rate(epoch, num_epochs)           
            lr = self.optimizer.param_groups[0]["lr"]

            # Train step
            for batch in self.train_loader:
                loss, stats = self._train_step(batch)
                epoch_loss += loss
                self.global_step += 1

                if self.wandb:
                    wandb.log({
                        f"{self.log_prefix}train/loss": loss,
                        f"{self.log_prefix}train/lr": lr,
                        **{f"{self.log_prefix}train/{k}": v for k, v in stats.items()},
                        self.prefix_globalstep: self.global_step,
                    })
                
                progress_bar.set_postfix({"loss": f"{loss:.4f}", "lr": f"{lr:.6f}"})
                progress_bar.update(1)

            # Metrics
            avg_train_loss = epoch_loss / len(self.train_loader)
            if self.wandb: 
                wandb.log({f"{self.log_prefix}train/epoch_loss": avg_train_loss,
                            "stage": self.training_stage,
                            self.prefix_epoch: epoch,
                        })

            if self.scheduler:
                self.scheduler.step()
                if self.wandb:
                    wandb.log({f"{self.log_prefix}train/lr": self.optimizer.param_groups[0]["lr"],
                                "stage": self.training_stage,
                                 self.prefix_epoch: epoch})

            # Evaluation and checkpoint
            val_interval = self.cfg.trainer.eval_frequency

            if (epoch + 1) % val_interval == 0:
                score, is_best = self.evaluate()
                # Early Stopping Logic
                if self.early_stopping_patience:
                    if is_best:
                        self.early_stop_counter = 0
                    else:
                        self.early_stop_counter += 1
                        if self.early_stop_counter >= self.early_stopping_patience:
                            logger.warning(f"Early stopping triggered at epoch {epoch}")
                            break
        
        progress_bar.close()
        logger.info(f"Training Stage {self.training_stage} Completed.")
   
    def toggle_backbone_freeze(self, freeze: bool):
        """
        If freeze is True: Everything (Backbone + Projector) is frozen except the classifier.
        If freeze is False: Everything (including the classifier) is trainable.
        """
        if freeze:
            self.model.requires_grad_(False)     

            # Unfreeze ONLY the classification head
            if self.model.classifier is not None:
                self.model.classifier.requires_grad_(True)
                logger.info("MODE: Linear Evaluation. Backbone & Projector are FROZEN. Training ONLY the Classifier.")
            else:
                logger.warning("Attempted to freeze backbone, but no classifier was found to unfreeze!")
        
        else:
            # Everything is trainable
            self.model.requires_grad_(True)
            logger.info("MODE: Full Fine-tuning. Everything is UNFROZEN.")

        # Debug trainable layers
        trainable_params = [name for name, p in self.model.named_parameters() if p.requires_grad]
        logger.info(f"Actual Trainable Params: {len(trainable_params)}")

        for name in trainable_params:
            logger.debug(f"Training: {name}")
        
    def fit(self, num_epochs: int, finish_wandb_run:bool=True):
        """Standard end-to-end training."""
        logger.info(f">>> STARTING STANDARD TRAINING")        
        # Ensure all parameters are trainable
        for param in self.model.parameters():
            param.requires_grad = True
            
        self.train(num_epochs)
        if self.wandb and finish_wandb_run:
            wandb.finish()

        return self.best_score

    ## --------------------------------------------------------
    ## FINETUNING
    ## --------------------------------------------------------

    def _train_step_joint(self, batch: Dict, epoch: int) -> Tuple[float, Dict]:
        """
        Joint contrastive step for the HypGCD-style CategoryDiscoveryLoss.
        """
        self.model.train()
        batch = self._move_batch_to_device(batch)

        labeled_batch = batch["labeled"]
        unlabeled_batch = batch["unlabeled"]

        x_l = labeled_batch["img"]
        y_l = labeled_batch["label"]
        x_u1 = unlabeled_batch["img"][0]
        x_u2 = unlabeled_batch["img"][1]

        if not isinstance(x_l, (list, tuple)) or len(x_l) != 2:
            raise ValueError(
                f"[_train_step_joint] labeled_batch['img'] must be a 2-view list/tuple "
                f"(got {type(x_l)}). Set two_views=True on train_aug_labeled in "
                f"run_finetune.py."
            )
        x_l1, x_l2 = x_l[0], x_l[1]

        # if isinstance(x_l, (list, tuple)):
        #     x_l1, x_l2 = x_l[0], x_l[1]
        # else:
        #     x_l1 = x_l2 = x_l  # single labeled view reused across both streams

        self.optimizer.zero_grad()

        out_l1 = self.model(x_l1)
        out_l2 = self.model(x_l2)
        out_u1 = self.model(x_u1)
        out_u2 = self.model(x_u2)

        z_l1, z_l2 = out_l1["embeddings"], out_l2["embeddings"]   # [B_l, D]
        z_u1, z_u2 = out_u1["embeddings"], out_u2["embeddings"]   # [B_u, D]

        # Labeled rows first, then unlabeled — keep the SAME ordering in both views.
        z1 = torch.cat([z_l1, z_u1], dim=0)   # view-1 stream  [B_l+B_u, D]
        z2 = torch.cat([z_l2, z_u2], dim=0)   # view-2 stream  [B_l+B_u, D]

        mask_lab = torch.zeros(z1.shape[0], dtype=torch.bool, device=z1.device)
        mask_lab[: z_l1.shape[0]] = True

        loss, stats = self.loss_fn(
            z1=z1,
            z2=z2,
            labeled_targets=y_l,
            mask_lab=mask_lab,
            epoch=epoch,
        )

        if not torch.isfinite(loss):
            logger.warning(
                f"Non-finite loss ({loss.item()}) at step {self.global_step} "
                f"epoch {epoch} — skipping batch."
            )
            self.optimizer.zero_grad()
            return 0.0, stats

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.get("grad_clip", 1.0)
        )
        self.optimizer.step()

        with torch.no_grad():
            emb_norm_l = torch.norm(z_l1, dim=-1).mean().item()
            emb_norm_u = torch.norm(z_u1, dim=-1).mean().item()

            # Curvature actually used by the projector (falls back to cfg if no manifold param)
            curvatures = get_curvatures(self.model)
            c_proj = next(iter(curvatures.values()), None)
            c = c_proj if c_proj is not None else (self.curvature if self.curvature else 1e-9)

            radius = 1.0 / math.sqrt(c)
            all_norms = torch.cat([torch.norm(z_l1, dim=-1), torch.norm(z_u1, dim=-1)])
            max_norm = all_norms.max().item()
            lambda_vals = 2.0 / (1.0 - c * all_norms.pow(2).clamp(max=1.0 / c - 1e-6))

        stats.update({
            "embedding_norm_labeled": emb_norm_l,
            "embedding_norm_unlabeled": emb_norm_u,
            "grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
            "embedding_max_norm": max_norm,
            "embedding_max_norm_frac_of_radius": max_norm / radius,
            "conformal_factor_mean": lambda_vals.mean().item(),
            "conformal_factor_max": lambda_vals.max().item(),
            **{f"curvature/{k}": v for k, v in curvatures.items()},
        })
        return loss.item(), stats

    @staticmethod
    def set_backbone_finetune(model: nn.Module, grad_from_block: Optional[int]):
        """
       If grad_from_block is None: full finetune, every parameter trainable.

        If grad_from_block is an int: unfreezes the LAST `grad_from_block`
        transformer blocks of the backbone. Projector (and classifier, if present) always stay trainable
        """
        if grad_from_block is None:
            model.requires_grad_(True)
            freeze_curvature(model)
            logger.info("[finetune] Full finetune — all parameters trainable (curvature frozen).")
            return

        model.backbone.requires_grad_(False)

        block_params_by_index: Dict[int, List[torch.nn.Parameter]] = {}
        for name, p in model.backbone.named_parameters():
            if "block" not in name:
                continue
            try:
                block_num = int(name.split("block")[1].split(".")[1])
            except (IndexError, ValueError):
                continue
            block_params_by_index.setdefault(block_num, []).append(p)

        if not block_params_by_index:
            logger.warning(
                "[finetune] grad_from_block set but no 'block{i}.' parameters were "
                "found on the backbone -- nothing was unfrozen besides the projector."
            )
        else:
            num_blocks = max(block_params_by_index) + 1
            n_unfreeze = max(0, min(grad_from_block, num_blocks))
            unfreeze_from_index = num_blocks - n_unfreeze

            for block_num, params in block_params_by_index.items():
                if block_num >= unfreeze_from_index:
                    for p in params:
                        p.requires_grad = True

            logger.info(
                f"[finetune] backbone has {num_blocks} block(s); unfreezing the LAST "
                f"{n_unfreeze} (block index {unfreeze_from_index} through {num_blocks - 1}), "
                f"rest of the backbone stays frozen."
            )

        if getattr(model, "projector", None) is not None:
            model.projector.requires_grad_(True)
        if getattr(model, "classifier", None) is not None:
            model.classifier.requires_grad_(True)

        # Curvature is a fixed hyperparameter: re-freeze after requires_grad_(True)
        frozen = freeze_curvature(model)
        if frozen:
            logger.info(f"[finetune] curvature frozen: {frozen} | values={get_curvatures(model)}")

        n_train = sum(p.requires_grad for p in model.parameters())
        logger.info(f"[finetune] grad_from_block={grad_from_block} (last-N-blocks mode) | "
                    f"trainable tensors={n_train}")
 
    @torch.no_grad()
    def evaluate_cd(self) -> Tuple[float, bool]:
        """Evaluation for the finetuning stage (CD clustering metrics)."""
        self.model.eval()

        if self.cd_evaluator is None:
            raise RuntimeError("evaluate_cd called but cd_evaluator is None "
                                "(trainer not in FINETUNING mode).")

        eval_metrics = self.cd_evaluator.run(model=self.model, loader=self.eval_loader)

        # score = eval_metrics.get("emb/balanced_accuracy_all", None)
        old_weight = OmegaConf.select(self.cfg, "eval.old_weight", default=0.5)
        acc_old_probe = eval_metrics.get("emb/balanced_accuracy_old", 0.0)
        acc_new = eval_metrics.get("emb/balanced_accuracy_new", 0.0)
        score = old_weight * acc_old_probe + (1.0 - old_weight) * acc_new

        if score is None:
            logger.warning("[FINETUNE] no 'emb/balanced_accuracy_all' in metrics — defaulting to 0.0")
            score = 0.0

        if self.wandb:
            loggable = {k: v for k, v in eval_metrics.items() if k != "raw"}
            wandb.log({
                self.prefix_epoch: self.current_epoch,
                self.prefix_globalstep: self.global_step,
                f"{self.log_prefix}eval/score": score,
                **{f"{self.log_prefix}{k}": v for k, v in loggable.items()},
                **{f"{self.log_prefix}eval/curvature/{k}": v for k, v in get_curvatures(self.model).items()},
            })

        # logger.info(
        #     f"[FINETUNE Eval] Epoch {self.current_epoch} | "
        #     f"BAL all/old/new: "
        #     f"{eval_metrics.get('emb/balanced_accuracy_all', 0):.4f}/"
        #     f"{eval_metrics.get('emb/balanced_accuracy_old', 0):.4f}/"
        #     f"{eval_metrics.get('emb/balanced_accuracy_new', 0):.4f} | "
        #     f"ACC all/old/new: "
        #     f"{eval_metrics.get('emb/eval/cluster_acc_all', 0):.4f}/"
        #     f"{eval_metrics.get('emb/eval/cluster_acc_old', 0):.4f}/"
        #     f"{eval_metrics.get('emb/eval/cluster_acc_new', 0):.4f}"
        # )
        logger.info(
            f"[FINETUNE Eval] Epoch {self.current_epoch} | "
            f"SELECTION SCORE={score:.4f} (old_weight={old_weight}, "
            f"old_probe={acc_old_probe:.4f}, new={acc_new:.4f}) | "
            f"BAL all/old/new: "
            f"{eval_metrics.get('emb/balanced_accuracy_all', 0):.4f}/"
            f"{eval_metrics.get('emb/balanced_accuracy_old', 0):.4f}/"
            f"{eval_metrics.get('emb/balanced_accuracy_new', 0):.4f} | "
            f"ACC all/old/new: "
            f"{eval_metrics.get('emb/eval/cluster_acc_all', 0):.4f}/"
            f"{eval_metrics.get('emb/eval/cluster_acc_old', 0):.4f}/"
            f"{eval_metrics.get('emb/eval/cluster_acc_new', 0):.4f}"
        )
                

        is_best = self.save_checkpoint(score)
        self.model.train()
        return score, is_best
    
    
    def finetune(self, num_epochs: Optional[int] = None, finish_wandb_run: bool = True):
        """Joint CD finetuning with proper backbone freezing."""
        num_epochs = int(num_epochs if num_epochs is not None else self.cfg.trainer.epochs)
        logger.info(">>> STARTING CATEGORY-DISCOVERY FINETUNING")

        grad_from_block = OmegaConf.select(self.cfg, "model.grad_from_block", default=None)
        self.set_backbone_finetune(self.model, grad_from_block)

        if self.resume_from:
            ckpt = self.model_save_path / "latest_model.pt"
            if ckpt.exists():
                self.load_checkpoint(ckpt)
            else:
                logger.warning("Checkpoint not found, starting fresh")

        start_epoch = self.current_epoch
        total_iters = (num_epochs - start_epoch) * len(self.train_loader)
        progress_bar = tqdm(total=total_iters, desc=f"[{self.training_stage.upper()}]", dynamic_ncols=True)
        
        for epoch in range(start_epoch, num_epochs):
            self.current_epoch = epoch
            epoch_loss = 0.0

            if hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)

            if not self.scheduler:
                self.adjust_learning_rate(epoch, num_epochs)
            lr = self.optimizer.param_groups[0]["lr"]

            for batch in self.train_loader:
                loss, stats = self._train_step_joint(batch, epoch=epoch)
                epoch_loss += loss
                self.global_step += 1
                if self.wandb:
                    wandb.log({
                        f"{self.log_prefix}train/loss": loss,
                        f"{self.log_prefix}train/lr": lr,
                        **{f"{self.log_prefix}train/{k}": v for k, v in stats.items()},
                        self.prefix_globalstep: self.global_step,
                    })
                progress_bar.set_postfix({"loss": f"{loss:.4f}", "lr": f"{lr:.6f}"})
                progress_bar.update(1)

            avg_loss = epoch_loss / len(self.train_loader)
            logger.info(f"[FINETUNE] epoch={epoch} avg_loss={avg_loss:.4f}")
            if self.wandb:
                wandb.log({f"{self.log_prefix}train/epoch_loss": avg_loss, self.prefix_epoch: epoch})

            if self.scheduler:
                self.scheduler.step()

            if (epoch + 1) % self.cfg.trainer.eval_frequency == 0:
                score, is_best = self.evaluate_cd()
                if self.early_stopping_patience:
                    if is_best:
                        self.early_stop_counter = 0
                    else:
                        self.early_stop_counter += 1
                        if self.early_stop_counter >= self.early_stopping_patience:
                            logger.warning(f"Early stopping triggered at epoch {epoch}")
                            break

        progress_bar.close()
        logger.info(f"Finetuning stage {self.training_stage} completed.")
        if self.wandb and finish_wandb_run:
            wandb.finish()
        return self.best_score