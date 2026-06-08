from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from tqdm import tqdm
from loguru import logger
from omegaconf import DictConfig, OmegaConf
import wandb

from src.utils.enums import Space, UnifiedLabelMap
from experiments.category_discovery.cd_src.cd_trainer import seed_all
from experiments.category_discovery.cd_src.kmeans import GeometricSemiSupKMeans
from experiments.category_discovery.selex_src.selex_losses import HypSelExLoss
from experiments.category_discovery.selex_src.selex_prototypes import HypSelExPrototypeBank
from experiments.category_discovery.selex_src.selex_evaluator import HypSelExEvaluator
from functools import partial


class HypSelExTrainer:
    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        loss_fn: HypSelExLoss,
        proto_bank: HypSelExPrototypeBank,
        train_loader: DataLoader,
        proto_loader: DataLoader,
        eval_loader: DataLoader,
        optimizer: Optimizer,
        scheduler=None,
    ):
        self.cfg = cfg
        seed_all(cfg.seed)
        self.device = torch.device(cfg.device)
        self.space = Space(cfg.space.name)
        self.curvature = OmegaConf.select(cfg, "space.curvature", default=None)

        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        self.proto_bank = proto_bank
        self.train_loader = train_loader
        self.proto_loader = proto_loader
        self.eval_loader = eval_loader
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.proto_interval = int(getattr(cfg.trainer, "prototype_extraction_interval", 1))
        self.current_epoch = 0
        self.global_step = 0
        self.best_score = -float("inf")

        self.model_save_path = Path(cfg.model_path)
        self.model_save_path.mkdir(parents=True, exist_ok=True)

        self.wandb = False if cfg.wandb.mode == "disabled" else True
        if self.wandb:
            self._setup_wandb()

        self.num_total_classes = UnifiedLabelMap.num_classes()
        self.known_classes = len(UnifiedLabelMap.get_known_labels())
        semisup_cls = partial(
            GeometricSemiSupKMeans, space=self.space, curvature=self.curvature
        )
        self.evaluator = HypSelExEvaluator(
            device=self.device,
            semisup_kmeans_cls=semisup_cls,
            num_labeled_classes=self.known_classes,
            num_unlabeled_classes=self.num_total_classes - self.known_classes,
            space=self.space,
            curvature=self.curvature,
            unbalanced=getattr(self.cfg.trainer, "unbalanced", False),
        )
        logger.info(
            f"[HypSelExTrainer] space={self.space.name} c={self.curvature} "
            f"proto_interval={self.proto_interval} K={self.num_total_classes}"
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

    def _train_step(self, batch, epoch: int):
        self.model.train()
        images, class_labels, uq_idxs, mask_lab = batch
        x = torch.cat(images, dim=0).to(self.device)        # [2B, C, H, W]
        class_labels = class_labels.to(self.device)
        mask_lab = mask_lab.to(self.device).bool()
        uq_idxs = uq_idxs.to(self.device)

        self.optimizer.zero_grad()
        out = self.model(x)
        proj = out["embeddings"]
        backbone = out["features"].detach() # Euclidean feats for confusion factor

        confusion, proto_labels = self.proto_bank.build_confusion_factor(
            backbone, uq_idxs
        )

        loss, stats = self.loss_fn(
            proj_features=proj,
            mask_lab=mask_lab,
            class_labels=class_labels,
            confusion_factor=confusion,
            proto_labels_list=proto_labels,
            epoch=epoch,
        )

        if not torch.isfinite(loss):
            logger.warning(f"[HypSelEx] non-finite loss at step {self.global_step}; skip.")
            self.optimizer.zero_grad()
            return 0.0, stats

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.get("grad_clip", 1.0))
        self.optimizer.step()
        return float(loss.item()), stats

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        metrics = self.evaluator.run(model=self.model, loader=self.eval_loader)
        score = metrics.get("selex/ss_all", metrics.get("selex/km_all", 0.0))
        logger.info(
            f"[HypSelEx Eval] epoch={self.current_epoch} "
            f"ss_all={metrics.get('selex/ss_all', 0):.4f} "
            f"km_all={metrics.get('selex/km_all', 0):.4f}"
        )
        if self.wandb:
            loggable = {
                k: v for k, v in metrics.items() if not str(k).startswith("raw/")
            }
            wandb.log({
                "epoch": self.current_epoch,
                "global_step": self.global_step,
                "eval/score": score,
                **loggable,
            })

        if score > self.best_score:
            self.best_score = score
            torch.save(
                {"epoch": self.current_epoch, "model_state_dict": self.model.state_dict()},
                self.model_save_path / "best_model_hypselex.pt",
            )
            logger.info(f"[HypSelEx] new best score={score:.4f}")
        self.model.train()
        return score

    def train(self, num_epochs: int):
        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # prototype refresh
            if epoch % self.proto_interval == 0:
                logger.info(f"[HypSelEx] extracting prototypes @ epoch {epoch}")
                self.proto_bank.extract(self.model, self.proto_loader)

            # contrastive training
            self.model.train()
            epoch_loss = 0.0
            lr = self.optimizer.param_groups[0]["lr"] # track for logging
            pbar = tqdm(self.train_loader, desc=f"[HypSelEx e{epoch}]", dynamic_ncols=True)
            for batch in pbar:
                loss, stats = self._train_step(batch, epoch)
                epoch_loss += loss
                self.global_step += 1
                if self.wandb:
                    wandb.log({
                        "global_step": self.global_step,
                        "train/loss": loss,
                        "train/lr": lr,
                        **{f"train/{k}": v for k, v in stats.items()},
                    })

                pbar.set_postfix({"loss": f"{loss:.3f}",
                                  "λd": f"{stats.get('hypselex/lambda_distance', 0):.2f}"})

            if self.scheduler:
                self.scheduler.step()

            avg = epoch_loss / max(len(self.train_loader), 1)
            logger.info(f"[HypSelEx] epoch={epoch} avg_loss={avg:.4f}")

            if self.wandb:
                wandb.log({"epoch": epoch, "train/epoch_loss": avg})

            interval = int(getattr(self.cfg.trainer, "eval_frequency", 1))
            if (epoch + 1) % interval == 0:
                self.evaluate()

        logger.info("[HypSelEx] training complete.")
        if self.wandb:
            wandb.finish()

        return self.best_score

    def fit(self):
        for p in self.model.parameters():
            p.requires_grad = True
        return self.train(int(self.cfg.trainer.epochs))