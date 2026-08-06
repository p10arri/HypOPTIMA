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
    # Category Discovery
    PRETRAINING = "pretraining"
    FINETUNING = "finetuning"
    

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
    def class_names_NoCNV(cls) -> List[str]:
        return [c.name.lower() for c in cls if c!= "CNV"]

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
    

class UnifiedLabelMap:
    @classmethod
    def get_label_mapping(cls) -> Dict[int, int]:
        """
        Total clusters (K) = 10
        """
        lookup = {}
        
        # Map NineClassesLabel
        for i in range(NineClassesLabel.num_classes()):
            lookup[i] = i

        # Map Kermany 
        lookup[10] = 3   # Kermany.DME -> mapped to NineClassesLabel.DME
        lookup[12] = 5   # Kermany.NORMAL -> mapped to NineClassesLabel.HEALTHY 
        lookup[9] = 9    # Kermany.CNV -> unique
        lookup[11] = 6  # Kermany.DRUSEN -> mapped to NineClassesLabel.iAMD  
        
        return lookup

    @classmethod
    def get_label_name_map(cls) -> Dict[int, str]:
        name_map = {c.value: c.name for c in NineClassesLabel}
        name_map[9] = "CNV"
        return name_map
    
    @classmethod
    def num_classes(cls) -> int:
        return 9 # NineClassesLabel # Removed -> + Kermany.CNV
    
    @classmethod
    def get_mapped_label(cls, label: int) -> int:
        mapping = cls.get_label_mapping()
        return mapping.get(label, label)
    
    @classmethod
    def get_label_name(cls, label: int) -> str:
        mapped_label = cls.get_mapped_label(label)
        name_map = cls.get_label_name_map()
        
        # Fallback to 'UNKNOWN' label 
        return name_map.get(mapped_label, f"UNKNOWN_LABEL_{mapped_label}")
    @classmethod
    def get_all_label_names(cls) -> List[str]:
        name_map = cls.get_label_name_map()
        return [name_map.get(i, f"UNKNOWN_LABEL_{i}") for i in range(cls.num_classes())]
    @classmethod
    def get_known_labels(cls) -> List[int]:
        known_indices = [10,11,12]
        known_remap = [cls.get_mapped_label(idx) for idx in known_indices]
        return sorted(list(set(known_remap)))

    @classmethod
    def get_unknown_labels(cls) -> List[int]:
        known = set(cls.get_known_labels())
        return [i for i in range(cls.num_classes()) if i not in known]