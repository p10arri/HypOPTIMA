from __future__ import annotations
from typing import Dict, List, Union, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from tqdm import tqdm
from omegaconf import DictConfig, OmegaConf
import monai
import numpy as np
import math
from loguru import logger
from pathlib import Path
import wandb
import geoopt

from src.utils.enums import TrainingMode, Space, NineClassesLabel
from src.evaluator import Evaluator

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


def freeze_curvature(module: nn.Module) -> None:
    """Keep all geoopt curvatures (stored as `isp_c`) fixed."""
    for name, param in module.named_parameters():
        if "isp_c" in name:
            param.requires_grad = False

class Trainer:
    def __init__(self, 
                cfg: DictConfig, 
                model: nn.Module,
                loss_fn: nn.Module,
                train_loader: DataLoader, 
                eval_loader: DataLoader,               
                optimizer: Optimizer = None,
                scheduler: Optional[_LRScheduler] = None,
                wandb_prefix: str="", # For CV, wandb_prefix=fold_id -> Each run logged into its respective fold_id
                ):

        self.cfg = cfg
        seed_all(cfg.seed)
        self.device = self._setup_device()
        
        self.training_mode = TrainingMode(cfg.training_mode)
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

        self.evaluator = Evaluator(
            device=self.device, 
            space = self.space,
            training_mode=self.training_mode,
            hyp_c=self.curvature,
            k_list=cfg.get("eval_k_list", [1, 2, 4, 8, 16, 32])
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
            wandb.define_metric(f"{self.log_prefix}eval/*", step_metric="epoch")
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
                min_lr = init_lr * 0.001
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
            
        elif self.training_mode == TrainingMode.CONTRASTIVE:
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
            
        elif self.training_mode == TrainingMode.SIMSIAM:
            # TODO: Simsiam not tested!
            # SimSiam logic (assumes model returns projections/predictions) #TODO: Not integrated
            p1, p2, z1, z2 = self.model(images[0], images[1])
            loss, stats = self.loss_fn(p1, p2, z1, z2)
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
    def evaluate(self, is_3d=False) -> Tuple[float, bool]:
        
        if is_3d:
            eval_metrics = self.evaluator.run3d(
                        model=self.model, 
                        loader=self.eval_loader, 
                        loss_fn=self.loss_fn
                    )
        else:
            eval_metrics = self.evaluator.run(
                model=self.model, 
                loader=self.eval_loader, 
                loss_fn=self.loss_fn
            )

        # Determine the primary score for checkpointing
        # Supervised -> ROC AUC | Contrastive -> Recall@1
        if self.training_mode == TrainingMode.SUPERVISED or self.training_mode == TrainingMode.SUPERVISED3D:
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
                # Log Confusion Matrix
                if "confusion_matrix" in k:
                    wandb_logs[f"{self.log_prefix}eval/conf_mat"] = wandb.plot.confusion_matrix(
                        probs=None,
                        y_true = eval_metrics.pop("raw_y_true"), # Remove from dict so it's not logged as raw data
                        preds = eval_metrics.pop("raw_y_pred"),
                        class_names = NineClassesLabel.class_names()
                    )
                else:
                    wandb_logs[f"{self.log_prefix}{k}"] = v

            wandb.log(wandb_logs)

        logger.info(f"Epoch {self.current_epoch} | Eval Score ({self.training_mode.name}) {metric_name}= {score:.4f}")
        is_best = self.save_checkpoint(score)
        
        # Ensure model returns to training mode
        self.model.train()
        
        return score, is_best

    def train(self, num_epochs: int, is_3d=False):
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
                if is_3d:
                    loss, stats = self._train_step3d(batch)
                else:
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
                # wandb.log({f"{self.log_prefix}train/epoch_loss": avg_train_loss,
                #             "stage": self.training_stage,
                #             self.prefix_epoch: epoch,
                #         })
                curv = {f"{self.log_prefix}train/curvature/{n.replace('.isp_c', '')}":
                        torch.nn.functional.softplus(p).item()
                        for n, p in self.model.named_parameters() if "isp_c" in n}
                wandb.log({f"{self.log_prefix}train/epoch_loss": avg_train_loss,
                           "stage": self.training_stage,
                           self.prefix_epoch: epoch,
                           **curv})
            if self.scheduler:
                self.scheduler.step()
                if self.wandb:
                    wandb.log({f"{self.log_prefix}train/lr": self.optimizer.param_groups[0]["lr"],
                                "stage": self.training_stage,
                                 self.prefix_epoch: epoch})

            # Evaluation and checkpoint
            val_interval = self.cfg.trainer.eval_frequency

            if (epoch + 1) % val_interval == 0:
                score, is_best = self.evaluate(is_3d)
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
            if self.model.classifier is not None:
                self.model.classifier.requires_grad_(True)
                logger.info("MODE: Linear Evaluation. Backbone & Projector are FROZEN. Training ONLY the Classifier.")
            else:
                logger.warning("Attempted to freeze backbone, but no classifier was found to unfreeze!")
            freeze_curvature(self.model)          # <-- add
        else:
            self.model.requires_grad_(True)
            freeze_curvature(self.model)          # <-- add
            logger.info("MODE: Full Fine-tuning. Everything is UNFROZEN.")

        # Debug trainable layers
        trainable_params = [name for name, p in self.model.named_parameters() if p.requires_grad]
        logger.info(f"Actual Trainable Params: {len(trainable_params)}")

        for name in trainable_params:
            logger.debug(f"Training: {name}")
        
    def fit(self, num_epochs: int, is_3d:bool= False, finish_wandb_run:bool=True):
        """Standard end-to-end training."""
        logger.info(f">>> STARTING STANDARD TRAINING")        
        # Ensure all parameters are trainable
        for param in self.model.parameters():
            param.requires_grad = True
        freeze_curvature(self.model)
            
        self.train(num_epochs, is_3d=is_3d)
        if self.wandb and finish_wandb_run:
            wandb.finish()

        return self.best_score

    def linear_eval(self, pretrained_path: Union[str, Path], num_epochs:int, finish_wandb_run:bool=True):
        """Linear Evaluation"""
        logger.info(f">>> STARTING LINEAR EVALUATION | Source: {pretrained_path}")        

        # Load Weights
        pretrained_path = Path(pretrained_path)
        if not pretrained_path.exists():
            raise FileNotFoundError(f"Pretrained weights not found at: {pretrained_path}")
        
        checkpoint = torch.load(pretrained_path, map_location=self.device)

        # Extract weigths for backbone and projector
        pretrained_state = {
            k:v for k,v in checkpoint['model_state_dict'].items()
            if k.startswith('backbone') or k.startswith('projector')
        }


        # Load into model with strict=False to ignore the 'head' mismatch
        incompatible = self.model.load_state_dict(pretrained_state, strict=False)

        logger.info(f"Successfully loaded backbone. {len(pretrained_state)} tensors restored.")
        logger.debug(f"Head status: {incompatible.missing_keys}")

        # Freeze everything
        self.toggle_backbone_freeze(freeze=True)
        
        # Optimizer only tracks the trainable parameters (CLASSIFIER)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        if getattr(self.cfg.optimizer, "riemannian", False):
            self.optimizer = geoopt.optim.RiemannianAdam(trainable_params,
                                                    lr=self.cfg.optimizer.lr,
                                                    weight_decay=self.cfg.optimizer.weight_decay,
                                                    stabilize=10
                                                    )

        else:
            self.optimizer = torch.optim.AdamW(
                    trainable_params, 
                    lr=self.cfg.optimizer.lr, 
                    weight_decay=self.cfg.optimizer.weight_decay
                )

        self.train(num_epochs)
        
        if self.wandb and finish_wandb_run:
            wandb.finish()

        return self.best_score
    
    ## ---- 3D setup ----
    def _train_step3d(self, batch: Dict[str, torch.Tensor]) -> float:
        self.model.train()
        batch = self._move_batch_to_device(batch)
        
        # Unpack: images is a List[Tensor] of size [Slices, C, H, W]
        images = batch['img'] 
        targets = batch['label'] # [Batch_Size]

        self.optimizer.zero_grad()
        
        total_loss = 0.0
        batch_stats = {}
        all_outputs_for_stats = []
        
        # Contrastive Mode
        # images is List[List[Tensor]]: [[v1_vol1, v1_vol2, ...], [v2_vol1, v2_vol2, ...]]
        if self.training_mode == TrainingMode.CONTRASTIVE3D:
            vol_list_1 = images[0]
            vol_list_2 = images[1]
            num_volumes = len(vol_list_1)
            
            z1_embeddings = []
            z2_embeddings = []

            # Store features for Gromov-Wasserstein Regularization
            if self.gw_regularized:
                f1_features = []
                f2_features = []

            # Memory efficient volume iteration
            for i in range(num_volumes):
                v1 = vol_list_1[i]
                v2 = vol_list_2[i]
                logger.debug(f"DEBUG: Vol {i} raw shape (Expected [Slices, H, W]): {v1.shape}")

                out1_dict = self.model(vol_list_1[i])
                out2_dict = self.model(vol_list_2[i])
                z1 = out1_dict['embeddings'] # [1, D]
                z2 = out2_dict['embeddings'] # [1, D]
                z1_embeddings.append(z1)
                z2_embeddings.append(z2)

                if self.gw_regularized:
                    f1_features.append(out1_dict['features'])
                    f2_features.append(out2_dict['features'])
            
            all_z1 = torch.cat(z1_embeddings, dim=0)
            all_z2 = torch.cat(z2_embeddings, dim=0)
            

            if self.gw_regularized:
                all_f1 = torch.cat(f1_features, dim=0)
                all_f2 = torch.cat(f2_features, dim=0)

                loss, batch_stats = self.loss_fn(all_f1, all_f2, all_z1, all_z2)

            else:
                loss, batch_stats = self.loss_fn(all_z1, all_z2)
            loss.backward()
        
        # Supervised Mode
        # images is List[Tensor]: [vol1, vol2, vol3, ...]
        elif self.training_mode == TrainingMode.SUPERVISED3D:
            targets = batch['label']
            num_volumes = len(images)
            logits_list = []
        
            for i in range(num_volumes):
                vol = images[i]
                outputs_dict = self.model(vol)
                logits = outputs_dict['logits'] # [1, Num_Classes]

                # Scaled loss for gradient accumulation
                loss, stats_i = self.loss_fn(logits, targets[i:i+1])
                scaled_loss = loss / num_volumes
                scaled_loss.backward() 

                total_loss += loss.item()
                logits_list.append(logits.detach())
            
                # Aggregate stats across volumes
                for k, v in stats_i.items():
                    if isinstance(v, (int, float, torch.Tensor)):
                        batch_stats[k] = batch_stats.get(k, 0.0) + (v / num_volumes)
            
            all_outputs_for_stats = torch.cat(logits_list, dim=0)
        
        # OPTIMIZATION
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 
            self.cfg.get("grad_clip", 1.0)
        )
        self.optimizer.step()

        # Log metrics
        with torch.no_grad():
            emb_norm = torch.norm(all_outputs_for_stats, dim=-1).mean().item()

        batch_stats.update({
            "embedding_norm": emb_norm, 
            "grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
        })

        final_loss = total_loss if self.training_mode == TrainingMode.CONTRASTIVE3D else total_loss / num_volumes
        return final_loss, batch_stats

    def linear_eval3d(self, pretrained_path: Union[str, Path], num_epochs:int, finish_wandb_run:bool=True):
        """Linear Evaluation 3D"""
        logger.info(f">>> STARTING LINEAR EVALUATION 3D | Source: {pretrained_path}")        

        # Load Weights
        pretrained_path = Path(pretrained_path)
        if not pretrained_path.exists():
            raise FileNotFoundError(f"Pretrained weights not found at: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location=self.device)

        # Filter: keeps 9-class head (centroids) randomized
        backbone_state = {
            k: v for k, v in checkpoint['model_state_dict'].items() 
            if k.startswith('backbone')
        }

        # Load into model with strict=False to ignore the 'head' mismatch
        incompatible = self.model.load_state_dict(backbone_state, strict=False)
        logger.info(f"Successfully loaded backbone. {len(backbone_state)} tensors restored.")
        logger.debug(f"Head status: {incompatible.missing_keys}")

        # Freeze the backbone
        self.toggle_backbone_freeze(freeze=True)
        
        # Optimizer only tracks the head
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params, 
            lr=self.cfg.optimizer.lr, 
            weight_decay=self.cfg.optimizer.weight_decay
        )
        
        self.train(num_epochs, is_3d=True)
        
        if self.wandb and finish_wandb_run:
            wandb.finish()

        return self.best_score