import torch
import torch.nn as nn
from loguru import logger

from src.model.transformer import Transformer
from src.model.projector import Projector

from src.utils.enums import Space
from src.model.builder import GeometricModel
import torch
import torch.nn as nn
from loguru import logger
from typing import List, Union, Optional
from src.model.transformer import Transformer
from src.model.projector import Projector
from src.model.classifier import Classifier
from src.model.pooler import VolumeMeanPooler
from src.utils.enums import Space, TrainingMode


class MLPProjectionHead(nn.Module):
    """
    DINO-style MLP head: feat_dim -> hidden -> hidden -> bottleneck_dim.
    Learnable. Output is L2-normalized then scaled, ready for the geometric map.
    """
    def __init__(
        self,
        in_dim: int,
        bottleneck_dim: int = 256,
        hidden_dim: int = 2048,
        n_layers: int = 3,
        use_bn: bool = False,
    ):
        super().__init__()
        n_layers = max(n_layers, 1)
        if n_layers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(n_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)

class BottleneckGeometricProjector(nn.Module):
    """
    Wraps an MLP bottleneck head + a geometric (e.g. Poincare) .
    """
    def __init__(self, mlp_head: nn.Module, geometric_projector: nn.Module):
        super().__init__()
        self.mlp_head = mlp_head
        self.geometric_projector = geometric_projector
        self._last_bottleneck: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bottleneck = self.mlp_head(x)
        self._last_bottleneck = bottleneck
        return self.geometric_projector(bottleneck)

    @property
    def last_bottleneck(self) -> torch.Tensor:
        if self._last_bottleneck is None:
            raise RuntimeError(
                "[BottleneckGeometricProjector] no forward pass has been run yet "
                "— call the model/projector before reading last_bottleneck."
            )
        return self._last_bottleneck



def build_model_cd(cfg) -> nn.Module:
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

    backbone_dim = backbone.num_features
    use_mlp = cfg.model.get("mlp_projector", False)
    bottleneck_dim = cfg.model.get("mlp_dim", 256)
    if use_mlp:
        mlp_head = MLPProjectionHead(
            in_dim=backbone_dim,
            bottleneck_dim=bottleneck_dim,
            hidden_dim=cfg.model.get("head_hidden_dim", 2048),
            n_layers=cfg.model.get("head_n_layers", 3),
        )

        projector = BottleneckGeometricProjector(mlp_head, projector)
        logger.info(
            f"[build_model_cd] backbone_dim={backbone_dim} -> "
            f"MLP head -> bottleneck={bottleneck_dim} -> {space_type.value} map"
        )
    return GeometricModel(backbone, projector, classifier=None)
