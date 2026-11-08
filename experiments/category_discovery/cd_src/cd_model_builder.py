from __future__ import annotations

from typing import Optional, Dict

import torch.nn as nn

from src.utils.enums import Space, TrainingMode
from src.model.transformer import Transformer
from src.model.projector import Projector
from src.model.classifier import Classifier

from src.model.builder import GeometricModel

def build_cd_model(cfg, num_classes: int) -> nn.Module:
    backbone = Transformer(
        encoder_version=cfg.model.encoder_version, 
        pretrained=cfg.model.pretrained,
    )

    space_type = Space(cfg.space.name)
    curvature = cfg.space.get("curvature", 1.0)

    projector = Projector(
                    space=space_type,
                    curvature=curvature,
                    clip_r=cfg.space.get("clip_radius", 2.3)
                )

    classifier = Classifier(
        space=space_type,
        embed_dim=backbone.num_features,
        num_classes=num_classes,
        curvature=cfg.space.get("curvature", 1.0)
    )
    return GeometricModel(backbone, projector, classifier)