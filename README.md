# HypOPTIMA: Geometric Manifold Learning for Medical Imaging

**HypOPTIMA** is a research framework for evaluating how the choice of embedding geometry (**Euclidean**, **Spherical** or **Hyperbolic**) affects representation learning on OCT (Optical Coherence Tomography) B-scans.

It trains Vision Transformer (ViT) and DINO-style encoders with a geometry-specific projector and loss, and evaluates the resulting representations with linear evaluation, retrieval metrics, embedding visualisations and category discovery. The goal is to test whether non-Euclidean geometries capture the hierarchical, fine-grained structure of retinal pathologies better than flat space.

---

## Table of Contents

1. [Pathology Labels](#-pathology-labels)
2. [Key Features](#-key-features)
3. [Installation & Usage](#-installation--usage)
4. [Project Structure](#-project-structure)
5. [What Each Part Does](#-what-each-part-does)
6. [Experiments](#-experiments)
7. [Outputs & Visualisation](#-outputs--visualisation)

---

## 📋 Pathology Labels

A strict mapping in `src/utils/enums.py` keeps labels consistent across training, evaluation and visualisation.

| ID | Name      | Clinical Description                          |
|----|-----------|-----------------------------------------------|
| 0  | CNV1      | Choroidal Neovascularization Type 1           |
| 1  | CNV2      | Choroidal Neovascularization Type 2           |
| 2  | CNV3      | Choroidal Neovascularization Type 3           |
| 3  | DME       | Diabetic Macular Edema                        |
| 4  | GA        | Geographic Atrophy                            |
| 5  | HEALTHY   | No Pathology Detected                         |
| 6  | IAMD      | Intermediate Age-related Macular Degeneration |
| 7  | RVO       | Retinal Vein Occlusion                        |
| 8  | STARGARDT | Stargardt Disease / Juvenile Macular Dystrophy |

For category discovery, the four Kermany classes (CNV, DME, DRUSEN, NORMAL) are added to this label space through `UnifiedLabelMap`, giving a unified label space used by the category-discovery experiments.

---

## 🚀 Key Features

* **Geometric diversity:** Euclidean, Spherical (hypersphere) and Hyperbolic (Poincaré ball) embedding spaces behind one common interface.
* **Backbones:** ViT (ViT-S/16, trained from scratch) and DINO-style encoders.
* **Geometry-aware losses:** pairwise cross-entropy contrastive loss with optional covariance and Gromov–Wasserstein regularisation.
* **Geometry-aware heads and clustering:** Euclidean, Spherical and Hyperbolic classifiers, plus Euclidean, Spherical and Hyperbolic (Fréchet-mean) KMeans.
* **Config-driven runs:** all hyperparameters live in Hydra configs, including sweepers for the augmentation cross-validation.
* **Confidence-aware visualisation:** spherical plots use logit-norm scaling to show model certainty as radius.
* **Comparative analytics:** automated confusion matrices, UMAP projections and delta confusion matrices that show the "geometric gain" over Euclidean baselines.

---

## 🛠 Installation & Usage

```bash
# Clone the repository
git clone https://github.com/<your-username>/HypOPTIMA.git
cd HypOPTIMA

# Install required packages
pip install -r requirements.txt

# Train an experiment with the settings in config/config.yaml
python main.py experiment=ExperimentName

# Evaluate trained models only (no training)
python run_evaluation.py
```

Any value from `config/` can be overridden on the command line, for example:

```bash
python main.py experiment=HypViT space=hyperbolic model=vit optimizer.lr=1e-4
```

Ready-made launch scripts for the training runs, test runs and the learning-rate / weight-decay grid search are in `bin/`.

---

## 📂 Project Structure

```
HypOPTIMA/
├── main.py                     # Entry point for training
├── run_evaluation.py           # Entry point for evaluation only
├── requirements.txt            # Project dependencies
├── README.md                   # Project documentation
│
├── bin/                        # Launch scripts
│   └── gridsearch_lr_wd/       #   learning-rate / weight-decay grid search
│
├── config/                     # Hydra configuration (all hyperparameters)
│   ├── config.yaml             #   main config, composes the groups below
│   ├── augmentations/          #   augmentation pipelines and strength variants
│   │   └── variants/           #     heavy / normal / oct_heavy / oct_normal
│   ├── hydra/sweeper/          #   sweeper configs for augmentation cross-validation
│   ├── model/                  #   backbone configuration (vit.yaml)
│   └── space/                  #   geometry configuration (euclidean / spherical / hyperbolic)
│
├── src/                        # Core library
│   ├── data/                   #   datasets, samplers, augmentations
│   ├── model/                  #   backbone, projector, classifier, model assembly
│   ├── utils/                  #   enums, hyperbolic maths helpers
│   ├── scripts/                #   auxiliary scripts
│   ├── trainer.py              #   training loop
│   ├── losses.py               #   loss functions
│   ├── evaluator.py            #   metrics and diagnostics
│   └── visualizer.py           #   plotting engine
│
├── experiments/                # Self-contained experiment studies
│   ├── euclidean_classifier/   #   frozen backbones read out with a Euclidean classifier
│   ├── hyperbolic_classifier/  #   frozen backbones read out with a hyperbolic classifier
│   ├── regularization/         #   covariance and Gromov–Wasserstein regularisation
│   ├── category_discovery_v1/  #   category discovery (the final, correct experiment)
│   └── category_discovery/     #   earlier category discovery prototype (superseded)
│
├── gridsearch/                 # Results of the hyperparameter grid searches
│   └── results/                #   metrics and data_plots
│
├── OPTIMA/                     # Dataset metadata
│   └── processed/              #   processed CSV files per dataset (nineclasses, kermany, test subsets)
│
└── results/                    # All experimental outputs
    ├── plots/                  #   main experiments, one folder per model
    ├── plots_category_discovery/
    ├── plots_regularization/
    └── evaluation_summary.csv  #   aggregated metrics across experiments
```

---

## 🧩 What Each Part Does

### Entry points

| File | Purpose |
|------|---------|
| `main.py` | Runs a training experiment. Reads the Hydra config, builds the data loaders, model, loss and optimiser, then trains and saves checkpoints and logs. |
| `run_evaluation.py` | Runs evaluation only. Loads saved checkpoints, computes the metrics and writes the plots and summary CSV, without any training. |

### `bin/`

Shell scripts that launch the training runs, the test runs and the learning-rate / weight-decay grid search with the right config overrides. `bin/gridsearch_lr_wd/` holds the grid search launchers.

### `config/`

All hyperparameters, managed with [Hydra](https://hydra.cc).

| Path | Purpose |
|------|---------|
| `config.yaml` | Main config that composes the groups below and holds training, data and logging settings. |
| `augmentations/` | Augmentation pipelines: `normal`, `heavy`, `oct_normal` and `oct_heavy`. |
| `augmentations/variants/` | Strength variants of each pipeline (for example light, medium, heavy, superheavy), used by the augmentation grid search. |
| `hydra/sweeper/` | Sweeper configs (`aug_search_*`) that run the 5-fold cross-validated augmentation search for each pipeline. |
| `model/vit.yaml` | Backbone settings (ViT encoder version, pretrained or from scratch). |
| `space/` | Geometry settings: `euclidean`, `spherical` and `hyperbolic` (curvature, clipping radius, temperature). |

### `src/` (core library)

| Path | Purpose |
|------|---------|
| `data/augmentations.py` | Transform pipelines: `NormalAugmentations`, `HeavyAugmentations`, `OCTNormalAugmentations`, `OCTHeavyAugmentations` and `TestTransform`. |
| `data/sampler.py` | Samplers, for example `UniqueSubsetSampler` and `AllClassesKSampler` (class-balanced mini-batches). |
| `data/dataset_builder.py` | `NineClassesDataset` and `NineClassesDatasetLoader`: read the dataset CSVs and build train, validation and test loaders. |
| `model/transformer.py` | Builds the ViT / DINO encoder backbone. |
| `model/projector.py` | Parameter-free projector that maps backbone features into the target geometry (identity, unit sphere, Poincaré ball). |
| `model/classifier.py` | Geometry-matched linear classifier heads (Euclidean, Spherical, Hyperbolic MLR). |
| `model/builder.py` | `GeometricModel`: assembles backbone, projector and classifier, and returns features, embeddings and logits. |
| `model/hyperbolic.py`, `model/tools.py` | Hyperbolic module (`ToPoincare`) and model wrapper utilities. |
| `utils/enums.py` | Central hub: `Space`, `TrainingMode`, label enums (`NineClassesLabel`, `KermanyLabel`, `UnifiedLabelMap`), dataset splits. |
| `utils/hyperbolic_functions.py` | Hyperbolic maths: exponential and logarithmic maps, Möbius operations, distances. |
| `scripts/` | Auxiliary scripts. |
| `trainer.py` | Training and validation loop, learning-rate schedule (linear warmup and cosine decay), checkpointing, early stopping and Weights & Biases logging. |
| `losses.py` | Cross-entropy, pairwise cross-entropy contrastive loss, and its covariance-regularised and Gromov–Wasserstein-regularised variants. |
| `evaluator.py` | Diagnostics: Recall@k, ROC-AUC, accuracy, F1, confusion matrices and manifold distances. |
| `visualizer.py` | Plotting engine: UMAP embedding projections (Euclidean plane, unit circle, Poincaré disk), confusion matrices, delta confusion matrices and class-distance plots. |

### `experiments/`

| Folder | Purpose |
|--------|---------|
| `euclidean_classifier/` | Reads every frozen pretrained backbone (EucViT, SphViT, HypViT) through a Euclidean classifier, to separate the effect of the representation from that of the classifier. Includes the supervised baseline for reference. |
| `hyperbolic_classifier/` | The counterpart: the same backbones read through a hyperbolic classifier. |
| `regularization/` | Contrastive pretraining with the covariance regulariser and the Gromov–Wasserstein consistency term, for all three geometries. |
| `category_discovery_v1/` | The final category-discovery experiment: labeled and unlabeled data loaders, a HypGCD-style contrastive loss, semi-supervised geometric KMeans evaluation, training and evaluation entry points, and visualisation. `src/` holds the implementation and `debug/` holds sanity checks. |
| `category_discovery/` | Earlier category-discovery prototype, kept for reference only. Use `category_discovery_v1/` instead. |

### `category_discovery_v1/src/` in detail

| File | Purpose |
|------|---------|
| `kermany_dataset_builder.py` | Builds the Kermany dataset loaders from the processed CSVs. |
| `joint_loader.py` | `OCTCategoryDiscoveryLoader` splits the data into labeled and unlabeled streams, tags each sample's source and builds the joint train, validation and test loaders. |
| `cd_sampler.py` | Class-balanced samplers for the labeled stream. |
| `cd_losses.py` | `CategoryDiscoveryLoss`: InfoNCE plus SupCon, blended between angular and hyperbolic-distance similarity. |
| `cd_model_builder.py` | `build_model_cd`: backbone with an optional MLP head and a geometric projector. |
| `cd_trainer.py` | `CategoryDiscoveryTrainer`: joint labeled and unlabeled training and CD evaluation. |
| `cd_evaluator.py` | Clusters the embeddings, matches clusters to classes with the Hungarian algorithm and reports accuracy on old and new classes. |
| `kmeans.py` | Euclidean, Spherical and Hyperbolic KMeans, including the semi-supervised variant used for evaluation. |
| `cd_visualizer.py` | Embedding projections with centroids, coloured by class and by labeled or unlabeled source. |

### `gridsearch/`

Stores the results of the hyperparameter searches (augmentation strength and learning rate / weight decay) and the plots made from them (`results/data_plots/`).

### `OPTIMA/`

Holds the dataset metadata: processed CSV files for the datasets used (`nineclasses`, `kermany`) and small `*_TEST` subsets for quick test runs.

### `results/`

All experimental outputs: plots per model and experiment, and the aggregated metrics in `evaluation_summary.csv`. Each experiment folder keeps its Hydra config snapshot, model checkpoints and plots.

---

## 🔬 Experiments

1. **Representation learning (main experiments).** Contrastive pretraining of EucViT, SphViT and HypViT, followed by linear evaluation and comparison with a fully supervised Euclidean baseline.
2. **Hyperparameter selection.** Augmentation cross-validation (Hydra sweepers in `config/hydra/sweeper/`) and the learning-rate / weight-decay grid search (`bin/gridsearch_lr_wd/`).
3. **Representation vs. classifier.** `euclidean_classifier/` and `hyperbolic_classifier/` read each frozen backbone through a fixed classifier geometry.
4. **Regularisation.** Covariance and Gromov–Wasserstein terms on the contrastive objective (`regularization/`).
5. **Category discovery.** Discovering unseen classes with a geometry-aware contrastive loss and semi-supervised KMeans (`category_discovery_v1/`).

---

## 📊 Outputs & Visualisation

**Global class performance.** A comparative per-class bar chart across all experiments.

**Manifold projections.**
* Euclidean: embeddings projected onto the 2D plane.
* Spherical: embeddings projected onto the 2D unit-circle boundary.
* Hyperbolic: embeddings projected onto the Poincaré disk.

**Per-experiment plots.** Each experiment folder under `results/` contains:

```
[EXPERIMENT_NAME]/
├── .hydra/                  # Hydra configuration snapshot
├── models/                  # best_model.pt and latest_model.pt checkpoints
└── plots/
    ├── embedding_projection.png
    ├── confusion_matrix.png
    ├── delta_geometric_gain.png
    └── class_distances_encoder.png
```

**Metrics summary.** Results are aggregated automatically into `results/evaluation_summary.csv`.