"""
debug_joint_test_loader_provenance.py

Answers, directly and empirically, the open question from the finetuning
pipeline review:

    "What do build_joint_test_loader() and build_joint_test_full_loader()
     in v1's OCTCategoryDiscoveryLoader actually pull data from -- and does
     that mean run_finetune.py's eval_loader (used for checkpoint selection
     during training) and run_category_discovery_evaluation.py's DEFAULT
     eval_loader (TEST_FULL=False) are drawing from the SAME data (i.e.
     best_model.pt was picked using the same rows you later report metrics
     on), or genuinely different splits?"

Two independent checks, run in order:

  CHECK 1 -- SOURCE INSPECTION (ground truth, no guessing)
      Prints the actual source of OCTCategoryDiscoveryLoader's __init__,
      build_dataloaders, build_joint_train_loader, build_joint_test_loader,
      and build_joint_test_full_loader via `inspect.getsource`, so you can
      see exactly which internal dataset attribute (.val_dataset,
      .test_dataset, or something else) each method reads from -- instead
      of reasoning from the non-v1 analogue.

  CHECK 2 -- EMPIRICAL OVERLAP
      Builds a fresh OCTCategoryDiscoveryLoader from one experiment's own
      resolved config (identical construction to run_finetune.py's and
      run_category_discovery_evaluation.py's eval setup), then:
        (a) builds build_joint_test_loader() TWICE, independently -- exactly
            mirroring "one instance inside run_finetune.py, one instance
            inside run_category_discovery_evaluation.py" -- and checks
            whether they contain the same samples.
        (b) builds build_joint_test_full_loader() and compares it against
            (a) the same way, to see whether TEST_FULL=True actually reaches
            different/additional data.
        (c) as a sanity anchor, also builds the underlying KermanyDatasetLoader's
            raw train_dataset/val_dataset/test_dataset directly and reports
            their sizes, so the joint-loader sizes above can be matched
            against something known.

      Per-sample identity is derived from whichever of {"path", "PatientID",
      "patient_id", "idx"} keys the dataset item actually exposes -- the
      script reports which keys it found rather than assuming any are
      present, and falls back to a pure size comparison if none are.

Run (from project root, so `experiments.*` / `src.*` imports resolve):
    python -m experiments.category_discovery_v1.debug.debug_joint_test_loader_provenance
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from loguru import logger
from omegaconf import DictConfig, OmegaConf

from src.data.augmentations import TestTransform
from src.data.dataset_builder import NineClassesDatasetLoader

from experiments.category_discovery_v1.src.kermany_dataset_builder import KermanyDatasetLoader
from experiments.category_discovery_v1.src.joint_loader import OCTCategoryDiscoveryLoader
from experiments.category_discovery_v1.src.cd_trainer import seed_all

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Any one experiment's saved config is enough -- this script only needs
# cfg.data.*/cfg.seed. The leakage question is about OCTCategoryDiscoveryLoader
# itself, not about any particular checkpoint's weights.
EXPERIMENT_CONFIGS_TO_TRY = {
    "EucViT_CD_finetuned": "results/EucViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
    "SphViT_CD_finetuned": "results/SphViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
    "HypViT_CD_finetuned": "results/HypViT_CD/pretrain/category_discovery_finetune/models/best_model.pt",
    "HypViT_Kermany_finetuned": "results/HypViT_Kermany/pretrain/category_discovery_finetune/models/best_model.pt",
}


# --------------------------------------------------------------------------
# Config loading (same pattern as the other debug scripts)
# --------------------------------------------------------------------------

def register_custom_resolvers():
    if not OmegaConf.has_resolver("hydra"):
        OmegaConf.register_new_resolver("hydra", lambda x: f"hydra_placeholder_{x}")


def resolve_model_path(rel_or_abs_path: str) -> Path:
    p = Path(rel_or_abs_path)
    if p.exists():
        return p
    return PROJECT_ROOT / rel_or_abs_path


def load_any_experiment_config() -> Optional[DictConfig]:
    """Loads the first experiment config found on disk. We only need
    cfg.data.*/cfg.seed -- not the model weights themselves."""
    register_custom_resolvers()
    for display_name, rel_ckpt_path in EXPERIMENT_CONFIGS_TO_TRY.items():
        model_path = resolve_model_path(rel_ckpt_path)
        if not model_path.exists():
            logger.warning(f"[{display_name}] checkpoint not found at {model_path}, trying next...")
            continue

        stage_root = model_path.parent.parent.parent
        config_path = stage_root / ".hydra" / "config.yaml"
        if not config_path.exists():
            config_search = list(stage_root.glob("config.yaml"))
            if not config_search:
                logger.warning(f"[{display_name}] no config.yaml found under {stage_root}, trying next...")
                continue
            config_path = config_search[0]

        logger.info(f"Using config from experiment '{display_name}': {config_path}")
        cfg = OmegaConf.load(config_path)
        for _ in range(2):
            try:
                OmegaConf.resolve(cfg)
            except Exception as e:
                logger.warning(f"Resolution partially failed: {e}")
        seed_all(cfg.seed)
        return cfg

    return None


# --------------------------------------------------------------------------
# CHECK 1 -- SOURCE INSPECTION
# --------------------------------------------------------------------------

def print_source_inspection():
    print(f"\n{'=' * 90}\nCHECK 1 -- SOURCE CODE of OCTCategoryDiscoveryLoader (v1)\n{'=' * 90}")

    methods_to_inspect = [
        "__init__",
        "build_dataloaders",
        "build_joint_train_loader",
        "build_joint_test_loader",
        "build_joint_test_full_loader",
    ]

    for method_name in methods_to_inspect:
        method = getattr(OCTCategoryDiscoveryLoader, method_name, None)
        print(f"\n--- OCTCategoryDiscoveryLoader.{method_name} " + "-" * 40)
        if method is None:
            print(f"  <method '{method_name}' does not exist on this class -- check the name>")
            continue
        try:
            print(inspect.getsource(method))
        except (OSError, TypeError) as e:
            print(f"  <could not retrieve source: {e}>")

    # The joint loader almost certainly wraps one of Kermany's own
    # train/val/test datasets -- print that too so both layers are visible.
    print(f"\n--- KermanyDatasetLoader.build_dataloaders " + "-" * 40)
    try:
        print(inspect.getsource(KermanyDatasetLoader.build_dataloaders))
    except (OSError, TypeError) as e:
        print(f"  <could not retrieve source: {e}>")


# --------------------------------------------------------------------------
# CHECK 2 -- EMPIRICAL OVERLAP
# --------------------------------------------------------------------------

def _build_cd_loader(cfg: DictConfig) -> OCTCategoryDiscoveryLoader:
    """Mirrors the exact eval-loader construction used in BOTH
    run_finetune.py and run_category_discovery_evaluation.py: same
    split_half='second', same seed, same exclude_cnv/normal_fraction/
    split_fraction on the Kermany side."""
    test_aug = TestTransform(image_size=cfg.data.image_size, two_views=False)

    nineclasses_loader = NineClassesDatasetLoader(
        batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory, train_transform=None, test_transform=test_aug,
    )
    kermany_loader = KermanyDatasetLoader(
        batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory, train_transform=None, test_transform=test_aug,
        seed=cfg.seed, exclude_cnv=False, normal_fraction=0.5, remap_to_contiguous=False,
        split_fraction=0.5, split_half="second",
    )
    return OCTCategoryDiscoveryLoader(
        nineclasses_builder=nineclasses_loader,
        kermany_builder=kermany_loader,
        test_transform=test_aug,
        seed=cfg.seed,
    )


def _dataset_size(dataloader) -> Optional[int]:
    try:
        return len(dataloader.dataset)
    except Exception:
        try:
            return len(dataloader)
        except Exception:
            return None


def _extract_identity(item: dict) -> Optional[Tuple]:
    """Best-effort unique identifier for one sample, using whichever of
    path/patient_id/idx keys the wrapper actually preserved. Returns None
    if none are present -- caller falls back to size-only comparison."""
    for key in ("path", "PatientID", "patient_id"):
        if key in item and "idx" in item:
            return (str(item[key]), int(item["idx"]))
    if "idx" in item:
        return ("idx_only", int(item["idx"]))
    if "path" in item:
        return ("path_only", str(item["path"]))
    return None


def _collect_identities(dataloader) -> Tuple[Set[Tuple], List[str]]:
    """Iterates the underlying dataset directly (not batched, to sidestep
    any collate_fn reshuffling) and gathers per-sample identities. Returns
    (identity_set, keys_found_on_the_first_item)."""
    ds = dataloader.dataset
    identities: Set[Tuple] = set()
    keys_found: List[str] = []

    n = len(ds)
    for i in range(n):
        item = ds[i]
        if i == 0:
            keys_found = sorted(k for k in item.keys() if k in ("path", "PatientID", "patient_id", "idx"))
        ident = _extract_identity(item)
        if ident is not None:
            identities.add(ident)

    return identities, keys_found


def run_empirical_overlap_check(cfg: DictConfig):
    print(f"\n{'=' * 90}\nCHECK 2 -- EMPIRICAL OVERLAP between eval loaders\n{'=' * 90}")

    # --- (c) sanity anchor: raw Kermany train/val/test sizes, built directly ---
    test_aug = TestTransform(image_size=cfg.data.image_size, two_views=False)
    anchor_kermany = KermanyDatasetLoader(
        batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory, train_transform=None, test_transform=test_aug,
        seed=cfg.seed, exclude_cnv=False, normal_fraction=0.5, remap_to_contiguous=False,
        split_fraction=0.5, split_half="second",
    )
    train_ds, val_ds, test_ds = anchor_kermany.build_datasets()
    print(f"  [anchor] KermanyDatasetLoader (split_half='second') raw sizes: "
          f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")
    print("  (compare the joint-loader sizes below against these three numbers)")

    # --- (a) two INDEPENDENT instances of build_joint_test_loader() ---
    # mirrors "one built inside run_finetune.py, one built inside
    # run_category_discovery_evaluation.py with TEST_FULL=False"
    cd_loader_A = _build_cd_loader(cfg)
    test_loader_A = cd_loader_A.build_joint_test_loader()

    cd_loader_B = _build_cd_loader(cfg)
    test_loader_B = cd_loader_B.build_joint_test_loader()

    size_A = _dataset_size(test_loader_A)
    size_B = _dataset_size(test_loader_B)
    print(f"\n  build_joint_test_loader() instance A (~run_finetune.py):                    size = {size_A}")
    print(f"  build_joint_test_loader() instance B (~run_category_discovery_evaluation.py): size = {size_B}")

    ids_A, keys_A = _collect_identities(test_loader_A)
    ids_B, keys_B = _collect_identities(test_loader_B)
    print(f"  identity keys found on samples: A={keys_A}  B={keys_B}")

    if ids_A and ids_B:
        overlap_AB = ids_A & ids_B
        pct = 100.0 * len(overlap_AB) / max(len(ids_A), 1)
        print(f"  overlap(A, B) = {len(overlap_AB)} / {len(ids_A)} samples ({pct:.1f}%)")
        if pct > 95:
            print("  -> VERDICT: build_joint_test_loader() is DETERMINISTIC across independent "
                  "instances (same seed -> same rows). run_finetune.py's eval_loader and "
                  "run_category_discovery_evaluation.py's DEFAULT (TEST_FULL=False) eval_loader "
                  "draw from THE SAME DATA -- best_model.pt was selected on the rows you later "
                  "report metrics on.")
        else:
            print("  -> VERDICT: independent instances diverge -- NOT simple leakage via "
                  "determinism (check whether seeding is actually applied consistently).")
    else:
        print("  -> No shared identity keys found on samples; falling back to SIZE comparison only.")
        if size_A is not None and size_A == size_B:
            print(f"  -> Sizes match exactly ({size_A}) -- strong circumstantial evidence of "
                  f"identical data, but re-run with dataset-level identity keys exposed "
                  f"(e.g. propagate 'path'/'idx' through EvalDatasetWrapper) for a firm verdict.")

    # --- (b) build_joint_test_full_loader(), compared against (a) ---
    cd_loader_C = _build_cd_loader(cfg)
    build_full = getattr(cd_loader_C, "build_joint_test_full_loader", None)
    if build_full is None:
        print("\n  build_joint_test_full_loader() not found on OCTCategoryDiscoveryLoader "
              "-- TEST_FULL=True in run_category_discovery_evaluation.py would currently crash. "
              "Check the method name against CHECK 1's source dump above.")
        return

    test_full_loader_C = build_full()
    size_C = _dataset_size(test_full_loader_C)
    print(f"\n  build_joint_test_full_loader() (TEST_FULL=True path): size = {size_C}")

    ids_C, keys_C = _collect_identities(test_full_loader_C)
    print(f"  identity keys found on samples: C={keys_C}")

    if ids_A and ids_C:
        overlap_AC = ids_A & ids_C
        pct_ac = 100.0 * len(overlap_AC) / max(len(ids_A), 1)
        print(f"  overlap(test_loader A, test_full_loader C) = {len(overlap_AC)} / {len(ids_A)} "
              f"of A's samples also appear in C ({pct_ac:.1f}%)")
        if pct_ac > 95 and size_C and size_A and size_C > size_A:
            print("  -> VERDICT: test_full_loader is a SUPERSET of test_loader (e.g. val+test "
                  "combined) -- TEST_FULL=True DOES reach additional held-out data beyond what "
                  "run_finetune.py already saw during training. Flipping TEST_FULL=True is a "
                  "plausible fix.")
        elif pct_ac > 95 and size_C == size_A:
            print("  -> VERDICT: test_full_loader and test_loader are THE SAME data despite the "
                  "different method name -- TEST_FULL=True would NOT fix the leakage. Final eval "
                  "needs to be pointed at .test_dataset explicitly instead.")
        else:
            print("  -> VERDICT: test_full_loader and test_loader diverge meaningfully -- they "
                  "pull from genuinely different splits.")
    else:
        if size_A is not None and size_C is not None:
            relation = "DIFFERENT sizes -> likely different data" if size_A != size_C \
                else "SAME size -> suspicious, likely the same data"
            print(f"  size comparison only: test_loader={size_A}  test_full_loader={size_C}  ({relation})")


def main():
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    print_source_inspection()

    cfg = load_any_experiment_config()
    if cfg is None:
        logger.error("Could not load any experiment config -- cannot run the empirical overlap "
                      "check. Check EXPERIMENT_CONFIGS_TO_TRY paths.")
        return

    run_empirical_overlap_check(cfg)

    print(f"\n{'=' * 90}\nDONE. Cross-reference CHECK 1's source code against CHECK 2's empirical "
          f"verdict -- they should agree.\n{'=' * 90}")


if __name__ == "__main__":
    main()