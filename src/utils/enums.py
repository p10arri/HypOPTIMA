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
        return 10 # NineClassesLabel + Kermany.CNV
    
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



if __name__ == "__main__":
    print("=" * 70)
    print("           UNION LABEL MAP OUTPUTS VERIFICATION               ")
    print("=" * 70)
    
    lookup = UnionLabelMap.get_label_group_lookup()
    uncollapsed_names = UnionLabelMap.get_uncollapsed_names()
    
    # Raw labels
    source_names = {}
    for c in NineClassesLabel:
        source_names[c.value] = f"NineClasses.{c.name}"
    for c in KermanyLabel:
        source_names[c.value] = f"Kermany.{c.name}"
        
    print(f"\n[INFO]: Reported Total Unified Classes: {UnionLabelMap.num_classes()}")
    
    print("\n--- Mapping Evaluations ---")
    print(f"{'Raw ID':<8} | {'Original Dataset Source':<25} | {'Mapped ID':<10} | {'Uncollapsed String Name Assigned':<30}")
    print("-" * 80)
    
    # Process every legal input ID from 0 to 12
    for raw_id in range(13):
        mapped_id = lookup.get(raw_id, None)
        string_name = uncollapsed_names.get(mapped_id, f"⚠️ MISSING (Fallback: '{mapped_id}')") if mapped_id is not None else "N/A"
        src = source_names.get(raw_id, "Unknown")
        
        print(f"{raw_id:<8} | {src:<25} | {str(mapped_id):<10} | {string_name:<30}")
        
    print("\n--- Integrity & Collision Checks ---")
    
    # Detect Collisions: Check if multiple raw IDs map to the same target ID unexpectedly
    from collections import defaultdict
    reverse_lookup = defaultdict(list)
    for k, v in lookup.items():
        reverse_lookup[v].append(k)
        
    collisions_found = False
    for mapped_id, raw_ids in sorted(reverse_lookup.items()):
        if len(raw_ids) > 1:
            # Expected {3, 10} and {5, 12} to group together.
            group_sources = [source_names.get(rid, str(rid)) for rid in raw_ids]
            print(f"🔄 Mapped ID {mapped_id} combines raw IDs: {raw_ids} -> ({', '.join(group_sources)})")
            
            # Overlaps
            overlapping_primary = [rid for rid in raw_ids if rid < NineClassesLabel.num_classes() and rid != mapped_id]
            if overlapping_primary:
                collisions_found = True
                print(f"   🚨 CRITICAL COLLISION: This grouping accidentally overwrites primary class IDs: {overlapping_primary}")

    # Check for structural leaks beyond num_classes boundary
    out_of_bounds = [v for v in lookup.values() if v >= UnionLabelMap.num_classes()]
    if out_of_bounds:
        print(f"⚠️  OUT-OF-BOUNDS WARNING: Generated Mapped IDs {out_of_bounds} exceed maximum declared classes ({UnionLabelMap.num_classes()}).")
    elif not collisions_found:
        print("✅ No critical index mapping issues detected.")
        
    print("=" * 70)