from __future__ import annotations
from typing import Dict, Optional, Tuple, List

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

from experiments.category_discovery.cd_src.cd_losses import CategoryDiscoveryLoss
from experiments.category_discovery.cd_src.cd_evaluator import CategoryDiscoveryEvaluator
from src.utils.enums import Space, UnifiedLabelMap

def seed_all(seed: int):
    np.random.seed(seed)
    monai.utils.set_determinism(seed=seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Set random seed to {seed}")


class CategoryDiscoveryTrainer:
    """
    Trainer for joint labeled + unlabeled training.

    Expects joint batches of form:
        batch = {
            "labeled": {
                "img": Tensor[B,C,H,W],
                "label": Tensor[B]
            },
            "unlabeled": {
                "img": [Tensor[B,C,H,W], Tensor[B,C,H,W]],
                "label": Tensor[B]   # ignored (used only for evaluation sanity)
            }
        }

    Training losses: CategoryDiscoveryLoss
    """

    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        loss_fn: CategoryDiscoveryLoss,
        joint_train_loader: DataLoader,
        eval_loader: DataLoader,
        optimizer: Optimizer,
        scheduler: Optional[_LRScheduler] = None,
    ):
        self.cfg = cfg
        seed_all(cfg.seed)

        self.device = torch.device(cfg.device)

        self.space = Space(cfg.space.name)
        self.curvature = OmegaConf.select(cfg, "space.curvature", default=None)

        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.train_loader = joint_train_loader
        self.eval_loader = eval_loader
        self.training_stage = cfg.stage_name

        self.current_epoch = 0
        self.global_step = 0
        self.best_score = -float("inf")

        self.resume_from = cfg.trainer.resume_from

        self.model_save_path = Path(cfg.model_path)
        self.model_save_path.mkdir(parents=True, exist_ok=True)

        self.wandb = False if cfg.wandb.mode == "disabled" else True
        if self.wandb:
            self._setup_wandb()

        # Union of labels
        self.num_total_classes = UnifiedLabelMap.num_classes()
        self.known_classes = len(UnifiedLabelMap.get_known_labels())

        self.evaluator = CategoryDiscoveryEvaluator(
            device=self.device,
            num_known_classes = self.known_classes,
            num_total_classes = self.num_total_classes,
            space=self.space,
            curvature=self.curvature,
        )

        logger.info(
            f"CategoryDiscoveryTrainer Initialized | "
            f"Space={self.space.name} (c={self.curvature}) | "
            f"Model={self.model.__class__.__name__} |"
            f"Evaluation Total Classes (K)={self.num_total_classes}"
        )

    def _setup_wandb(self):
        wandb.init(
            project=self.cfg.wandb.project,
            entity=self.cfg.wandb.entity,
            name=self.cfg.wandb.run_name,
            mode=self.cfg.wandb.mode,
            notes=self.cfg.wandb.notes,
            resume=self.cfg.wandb.resume,
            config=OmegaConf.to_container(self.cfg, resolve=True),
        )
        wandb.define_metric("epoch")
        wandb.define_metric("global_step")
        wandb.define_metric("train/*", step_metric="global_step")
        wandb.define_metric("eval/*", step_metric="epoch")

    def _move_batch_to_device(self, batch):
        """Move a batch (dict, list, or tensor) to the target device."""
        if isinstance(batch, torch.Tensor):
            return batch.to(self.device)
        if isinstance(batch, dict):
            return {k: self._move_batch_to_device(v) for k, v in batch.items()}
        if isinstance(batch, list):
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
                min_lr = init_lr * 0.01 # NOTE: Changed from 0.001
                decay_ratio = 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup_epochs) / (max_epoch - warmup_epochs)))
                lr = min_lr + (init_lr - min_lr) * decay_ratio

            param_group["lr"] = init_lr if fix_lr else lr

    def save_checkpoint(self, current_score: float):
        is_best = current_score > self.best_score
        if is_best:
            self.best_score = current_score
            logger.info(f"New best model found! Score={current_score:.4f}")

        if self.cfg.get("fast_dev_run", False):
            logger.debug("Fast dev run enabled: Skipping checkpoint file generation.")
            return is_best

        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_score": self.best_score,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "config": OmegaConf.to_container(self.cfg, resolve=True),
        }

        latest_path = self.model_save_path / "latest_model.pt"
        best_path = self.model_save_path / "best_model.pt"

        torch.save(checkpoint, latest_path)
        if is_best:
            torch.save(checkpoint, best_path)
            # NOTE: Removed not to populate wandb (max capacity 200GB of free version)
            # if self.wandb:
            #     artifact_metadata = {"score": current_score, "epoch": self.current_epoch}
            #     artifact = wandb.Artifact(
            #         name=f"{self.cfg.experiment}_best_model", 
            #         type="model",
            #         metadata= artifact_metadata
            #     )
            #     artifact.add_file(str(best_path))           
            #     wandb.log_artifact(artifact)
        
        self.model.train()        
        return is_best

    def load_checkpoint(self, checkpoint_path: Path):
        if not checkpoint_path.exists():
            logger.error(f"No checkpoint found at {checkpoint_path}")
            return
        
        checkpoint = torch.load(checkpoint_path, weights_only=False)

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

    # --------------------------------------------------
    # JOINT TRAIN STEP
    # --------------------------------------------------
    # def _train_step_joint(
    #         self, 
    #         batch: Dict, 
    #         epoch:int,
    #     ) -> Tuple[float, Dict]:

    #     self.model.train()
    #     batch = self._move_batch_to_device(batch)

    #     labeled_batch = batch["labeled"]
    #     unlabeled_batch = batch["unlabeled"]

    #     x_l = labeled_batch["img"]
    #     y_l = labeled_batch["label"]
    #     x_u1 = unlabeled_batch["img"][0]
    #     x_u2 = unlabeled_batch["img"][1]
        
    #     self.optimizer.zero_grad()

    #     out_l = self.model(x_l)
    #     out_u1 = self.model(x_u1)
    #     out_u2 = self.model(x_u2)

    #     logits_l = out_l["logits"] # grad flow-> CE only
    #     z1 = out_u1["embeddings"]
    #     z2 = out_u2["embeddings"]
    #     f1 = out_u1["features"]
    #     f2 = out_u2["features"]

    #     # Detach labeled logits from the distillation
    #     logits_l_sg = logits_l.detach()
    #     all_logits  = torch.cat([
    #         logits_l_sg, out_u1["logits"],   # view 1
    #         logits_l_sg, out_u2["logits"],   # view 2
    #     ], dim=0)
        
    #     loss, stats = self.loss_fn(
    #         labeled_logits=logits_l,
    #         labeled_targets=y_l,
    #         unlabeled_z1=z1,
    #         unlabeled_z2=z2,
    #         all_logits=all_logits,
    #         epoch=epoch,
    #         unlabeled_fx=f1,
    #         unlabeled_fy=f2,
    #     )

    #     # Guard against exploiding NaN
    #     if not torch.isfinite(loss):
    #         logger.warning(
    #             f"Non-finite loss ({loss.item()}) at step {self.global_step} "
    #             f"epoch {epoch} — skipping batch."
    #         )
    #         self.optimizer.zero_grad()
    #         return 0.0, stats
        
    #     loss.backward()

    #     grad_norm = torch.nn.utils.clip_grad_norm_(
    #         self.model.parameters(),
    #         self.cfg.get("grad_clip", 1.0)
    #     )
    #     self.optimizer.step()

    #     with torch.no_grad():
    #         emb_norm_l = torch.norm(out_l["embeddings"], dim=-1).mean().item()
    #         emb_norm_u = torch.norm(z1, dim=-1).mean().item()

    #     stats.update(
    #         {
    #         "embedding_norm_labeled": emb_norm_l,
    #         "embedding_norm_unlabeled": emb_norm_u,
    #         "grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
    #         }
    #     )

    #     return loss.item(), stats
    
    # ------------------------------------------------------------------
    # FINITE GUARDS
    # ------------------------------------------------------------------

    def _is_finite_tensors(self, inputs: List[Tuple[str, torch.tensor]]):
        """Returns True if ALL tensors are finite."""
        for name, tensor in inputs:
            if not torch.isfinite(tensor).all():
                n_nan = tensor.isnan().sum().item()
                n_inf = tensor.isinf().sum().item()
                logger.warning(f"[FiniteGuard] Non-finite '{name}' at step={self.global_step} "
                    f"— nan={n_nan} inf={n_inf} shape={tuple(tensor.shape)} —> skipping batch.")
                return False
        return True

    def _is_finite_loss(self, loss: torch.Tensor) -> bool:
        """Returns True if loss is a finite scalar."""
        if not torch.isfinite(loss):
            logger.warning(
                f"[FiniteGuard] Non-finite loss={loss.item():.6f} "
                f"at step={self.global_step} — skipping batch."
            )
            return False
        return True
    
    def _is_finite_gradients(self) -> bool:
        """Returns True if all parameter gradients are finite."""
        bad = [
            name for name, p in self.model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        if bad:
            logger.warning(
                f"[FiniteGuard] NaN/Inf gradients at step={self.global_step} "
                f"in {len(bad)} param(s): {bad[:5]}{'...' if len(bad) > 5 else ''} "
                f"— skipping update."
            )
            return False
        return True
 
    def _is_finite_weights(self) -> bool:
        """
        Returns True if all parameter values are finite.
        On failure: reloads best checkpoint automatically.
        """
        bad = [
            name for name, p in self.model.named_parameters()
            if not torch.isfinite(p.data).all()
        ]
        if not bad:
            return True
 
        logger.error(
            f"[FiniteGuard] NaN/Inf weights after optimizer step={self.global_step} "
            f"in {len(bad)} param(s): {bad[:5]}{'...' if len(bad) > 5 else ''} "
            f"— attempting checkpoint recovery."
        )
        best_path = self.model_save_path / "best_model.pt"
        if best_path.exists():
            self.load_checkpoint(best_path)
            self.model.train()
        else:
            logger.error("[FiniteGuard] No best checkpoint found — training is corrupted.")
        return False
    
    def _train_step_joint(
            self, 
            batch: Dict, 
            epoch:int,
        ) -> Tuple[float, Dict]:

        self.model.train()
        batch = self._move_batch_to_device(batch)

        labeled_batch = batch["labeled"]
        unlabeled_batch = batch["unlabeled"]

        # labeled: 1 view
        x_l = labeled_batch["img"]          # [B_l, C, H, W]
        y_l = labeled_batch["label"]        # [B_l]
        # unlabeled: 2 view
        x_u1 = unlabeled_batch["img"][0]    # [B_u, C, H, W]
        x_u2 = unlabeled_batch["img"][1]    # [B_u, C, H, W]
        
        if not self._is_finite_tensors([("x_l", x_l), ("x_u1", x_u1), ("x_u2", x_u2)]):
            return 0.0, {}
 
        self.optimizer.zero_grad()

        try:
            out_l  = self.model(x_l)    # 1 view labeled forward
            out_u1 = self.model(x_u1)   # 1st-view unlabeled forward
            out_u2 = self.model(x_u2)   # 2nd-view unlabeled forward
        except Exception as e:
            logger.warning(f"Forward pass failed at step {self.global_step}: {e} skipping.")
            self.optimizer.zero_grad()
            return 0.0, {}        

        logits_l  = out_l["logits"]       # [B_l, C]  — LIVE gradients, no detach
        logits_u1 = out_u1["logits"]      # [B_u, C]
        logits_u2 = out_u2["logits"]      # [B_u, C]
        z1        = out_u1["embeddings"]  # [B_u, D]
        z2        = out_u2["embeddings"]  # [B_u, D]
        f1        = out_u1["features"]    # [B_u, D_feat]
        f2        = out_u2["features"]    # [B_u, D_feat]

        if not self._is_finite_tensors(
            [("logits_l", logits_l), ("emb_u1", z1), ("emb_u2", z2)]
        ):
            self.optimizer.zero_grad()
            return 0.0, {}
               
        # all_logits build with NO detach on labeled
        all_logits = torch.cat([
            logits_l, logits_u1,   # view-1 half
            logits_l, logits_u2,   # view-2 half
        ], dim=0)


        loss, stats = self.loss_fn(
            labeled_logits=logits_l,
            labeled_targets=y_l,
            unlabeled_z1=z1,
            unlabeled_z2=z2,
            all_logits=all_logits,
            epoch=epoch,
            unlabeled_fx=f1,
            unlabeled_fy=f2,
        )

        if not self._is_finite_loss(loss):
            self.optimizer.zero_grad()
            return 0.0, stats

        loss.backward()

        if not self._is_finite_gradients():
            self.optimizer.zero_grad()
            return 0.0, stats
        
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.cfg.get("grad_clip", 1.0)
        )

        self.optimizer.step()

        if not self._is_finite_weights():
            return 0.0, stats

        with torch.no_grad():
            emb_norm_l = torch.norm(out_l["embeddings"], dim=-1).mean().item()
            emb_norm_u = torch.norm(z1, dim=-1).mean().item()

        stats.update({
            "embedding_norm_labeled":   emb_norm_l,
            "embedding_norm_unlabeled": emb_norm_u,
            "grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
        })
        return loss.item(), stats
    # --------------------------------------------------
    # EVALUATION
    # --------------------------------------------------
    @torch.no_grad()
    def evaluate(self) -> Tuple[float, bool]:
        self.model.eval()

        eval_metrics = self.evaluator.run(
            model=self.model,
            loader=self.eval_loader,
        )

        # Primary score: logit/argmax branch
        score = eval_metrics.get("eval/balanced_accuracy_all ", None)
        if score is None:
            logger.warning("No valid evaluation score found. Defaulting to 0.0")
            score = 0.0

        # strip raw entries
        loggable = {k: v for k, v in eval_metrics.items() if k != "raw"}

        if self.wandb:
            wandb.log({
                "epoch":       self.current_epoch,
                "global_step": self.global_step,
                "eval/score":  score,
                **loggable,
            })

        logger.info(
            f"[Eval | logit ] Epoch {self.current_epoch} | "
            f"BAL all/old/new: "
            f"{eval_metrics.get('balanced_accuracy_all', 0):.4f}/"
            f"{eval_metrics.get('balanced_accuracy_old', 0):.4f}/"
            f"{eval_metrics.get('balanced_accuracy_new', 0):.4f} | "
            f"RAW all/old/new: "
            f"All: {eval_metrics.get('eval/cluster_acc_all', 0):.4f} | "
            f"Old: {eval_metrics.get('eval/cluster_acc_old', 0):.4f} | "
            f"New: {eval_metrics.get('eval/cluster_acc_new', 0):.4f}"
        )
        logger.info(
            f"[Eval | emb  ] Epoch {self.current_epoch} | "
            f"BAL all: {eval_metrics.get('emb/balanced_accuracy_all', 0):.4f} | "
            f"RAW all: {eval_metrics.get('emb/eval/cluster_acc_all', 0):.4f}"
            f"RAW Old: {eval_metrics.get('emb/eval/cluster_acc_old', 0):.4f} | "
            f"RAW New: {eval_metrics.get('emb/eval/cluster_acc_new', 0):.4f}"
        )

        is_best = self.save_checkpoint(score)
        self.model.train()
        return score, is_best

    # --------------------------------------------------
    # MAIN TRAIN LOOP
    # --------------------------------------------------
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
            self.current_epoch = epoch

            epoch_loss = 0.0
            if not self.scheduler:
                self.adjust_learning_rate(epoch, num_epochs)

            lr = self.optimizer.param_groups[0]["lr"]

            for batch_idx, batch in enumerate(self.train_loader):
                loss, stats = self._train_step_joint(
                    batch, epoch=epoch,
                )

                epoch_loss += loss
                self.global_step += 1

                if self.wandb:
                    wandb.log(
                        {
                            "global_step": self.global_step,
                            "train/loss": loss,
                            "train/lr": lr,
                            **{f"train/{k}": v for k, v in stats.items()},
                        }
                    )

                progress_bar.set_postfix({"loss": f"{loss:.4f}", "lr": f"{lr:.6f}"})
                progress_bar.update(1)

            avg_loss = epoch_loss / len(self.train_loader)

            logger.info(f"[Train] epoch={epoch} avg_loss={avg_loss:.4f}")

            if self.wandb:
                wandb.log({"epoch": epoch, "train/epoch_loss": avg_loss})

            if self.scheduler:
                self.scheduler.step()

            val_interval = self.cfg.trainer.eval_frequency
            if (epoch + 1) % val_interval == 0:
                self.evaluate()

        progress_bar.close()
        logger.info("Category discovery joint training completed.")

        if self.wandb:
            wandb.finish()

    def fit(self):
        num_epochs = int(self.cfg.trainer.epochs)

        logger.info(f">>> STARTING CATEGORY-DISCOVERY TRAINING") 

        for param in self.model.parameters():
            param.requires_grad = True

        self.train(num_epochs=num_epochs)
        if self.wandb:
            wandb.finish()
        
        return self.best_score