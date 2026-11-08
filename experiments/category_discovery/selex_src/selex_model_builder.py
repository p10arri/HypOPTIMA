from __future__ import annotations

import torch.nn as nn

from src.utils.enums import Space
from src.model.transformer import Transformer
from src.model.projector import Projector

from src.model.builder import GeometricModel

def build_hypselex_model(cfg) -> nn.Module:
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

    return GeometricModel(backbone, projector, classifier=None)