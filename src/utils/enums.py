from enum import Enum
from typing import List, Union, Dict
import torch
import numpy as np

class Space(Enum):
    EUCLIDEAN = "euclidean"
    SPHERICAL = "spherical"
    HYPERBOLIC = "hyperbolic"

class TrainingMode(Enum):
    # Standard supervised: 1 image -> logits -> CrossEntropy
    SUPERVISED = "supervised" 
    # Standard supervised on 3D dataset: 1 image -> logits -> AveragePooled -> CrossEntropy
    SUPERVISED3D = "supervised3d" 
    # Self-supervised/Metric: 2 views -> embeddings -> PairwiseCELoss
    CONTRASTIVE = "contrastive"       
    # Self-supervised/Metric: 2 views of volume-> embeddings -> AveragePooled -> Projected -> PairwiseCELoss
    CONTRASTIVE3D = "contrastive3d"
    # Siamese SSL: 2 views -> projection/prediction head -> Cosine Similarity
    SIMSIAM = "simsiam" # TODO: Not integrated
    # Category Discovery: unlabeled + labeled data combination for a join training mode
    CATEGORY_DISCOVERY = "category_discovery"
    

class DatasetSplit(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"

class NineClassesLabel(Enum):
    CNV1 = 0
    CNV2 = 1
    CNV3 = 2
    DME = 3
    GA = 4
    HEALTHY = 5
    IAMD = 6
    RVO = 7
    STARGARDT = 8

    @classmethod
    def num_classes(cls) -> int:
        return len(cls)
    
    @classmethod
    def class_names(cls) -> List[str]:
        return [c.name.lower() for c in cls]

    @classmethod
    def class_ids(cls) -> List[int]:
        return [c.value for c in cls]

    @classmethod
    def to_name(
        cls,
        labels: Union[int, List[int], torch.Tensor, np.ndarray]
    ) -> List[str]:
        # Professional handling of different input types
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy().flatten().tolist()
        elif isinstance(labels, np.ndarray):
            labels = labels.flatten().tolist()
        elif isinstance(labels, int):
            labels = [labels]
        
        # Maps the integer value back to the Enum name
        return [cls(label).name.lower() for label in labels]

    @classmethod
    def to_id(cls, names: Union[str, List[str]]) -> List[int]:
        if isinstance(names, str):
            names = [names]
        return [cls[name.upper()].value for name in names]

class Augmentation(Enum):
    NORMAL = "normal"
    HEAVY = "heavy"
    OCT_NORMAL = "oct_normal"
    OCT_HEAVY = "oct_heavy"

class OptimizerType(Enum):
    ADAM = "adam"
    SGD = "sgd"
    ADAMW = "adamw"

# Helper Functions
def to_space(value: str) -> Space:
    return Space(value)

def to_optimizer(value: str) -> OptimizerType:
    return OptimizerType(value)

def to_augmentation(value: str) -> Augmentation:
    return Augmentation(value)

# KERMANY
class KermanyLabel(Enum):
    CNV = 9
    DME = 10
    DRUSEN = 11
    NORMAL = 12

    @classmethod
    def num_classes(cls) -> int:
        return len(cls)

    @classmethod
    def class_names(cls) -> List[str]:
        return [c.name.lower() for c in cls]

    @classmethod
    def class_ids(cls) -> List[int]:
        return [c.value for c in cls]

    @classmethod
    def to_name(cls, labels):
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy().tolist()
        elif isinstance(labels, np.ndarray):
            labels = labels.tolist()
        elif isinstance(labels, int):
            labels = [labels]

        return [cls(label).name.lower() for label in labels]

    @classmethod
    def to_id(cls, names):
        if isinstance(names, str):
            names = [names]
        return [cls[name.upper()].value for name in names]
    

class UnionLabelMap:
    # NOTE: KermanyLabel.CNV is the disease space containing CNV1; CNV2 and CNV3; but these three do not comprehend the whole disease space.

    _LABEL_UNION_GROUPS = [
        {"name": "DME",     "ids": {3, 10}},       # {DME, Kermany.DME}
        {"name": "HEALTHY", "ids": {5, 12}},       # {HEALTHY, Kermany.NORMAL}
    ]

    @classmethod
    def get_label_group_lookup(cls) -> Dict[int, int]:
        """
        Total clusters (K) = 11
        """
        lookup = {}
        # Map all 9 primary known classes to themselves (0->0, 1->1, ..., 8->8)
        for i in range(NineClassesLabel.num_classes()):
            lookup[i] = i

        # Map the intersecting sets to a shared group index
        for group_idx, group in enumerate(cls._LABEL_UNION_GROUPS):
            for class_id in group["ids"]:
                lookup[class_id] = group_idx

        # Kermany.CNV
        lookup[9] = 9 
        
        # Kermany.DRUSEN
        lookup[11] = 10

        return lookup

    @classmethod
    def get_uncollapsed_names(cls) -> Dict[int, str]:
        name_map = {c.value: c.name for c in NineClassesLabel}
        
        name_map[9] = "CNV_NEW"
        name_map[10] = "DRUSEN_NEW"

        return name_map
    
    @classmethod
    def num_classes(cls) -> int:
        return 11
