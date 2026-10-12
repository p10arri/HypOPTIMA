#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- EXPERIMENT II: REGULARIZATION -----------------

echo "🚀 Starting Experiment Suite..."
echo "Git commit: $(git rev-parse --short HEAD)"

# Suffix to avoid overwriting previous results (set to "" to reuse old folders)
TAG="_v2"

# Fixed Weight Decay
WEIGHTDECAY="1e-4"

# Linear evaluation settings
AUG="normal"
LR="1e-3"


# NO REGULARIZATION (BASELINE)
echo " Starting Unregularized Baseline..."

# Hyperbolic ViT
# python main.py experiment=HypViT${TAG} \
#     fast_dev_run=False \
#     model=vit \
#     space=hyperbolic \
#     augmentations=oct_heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     optimizer.regularization=False \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

# PRETRAINED_EXPERIMENT="HypViT${TAG}"
# EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
# python  main.py \
#     experiment=$PRETRAINED_EXPERIMENT \
#     fast_dev_run=False \
#     ++wandb.mode=online \
#     ++wandb.run_name=$EXP_NAME \
#     ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
#     augmentations=$AUG \
#     optimizer.lr=$LR \
#     space=hyperbolic \
#     model=vit \
#     training_mode=supervised \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     optimizer.warmup_epochs=3 \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=5 \


# # COVARIANCE REGULARIZATION
# echo " Starting Covariance Regularization..."

# # Euclidean ViT
# python main.py experiment=EucViT_RegCovariance${TAG} \
#     fast_dev_run=False \
#     model=vit \
#     space=euclidean \
#     augmentations=oct_heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     optimizer.regularization=covariance \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

# PRETRAINED_EXPERIMENT="EucViT_RegCovariance${TAG}"
# EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
# python  main.py \
#     experiment=$PRETRAINED_EXPERIMENT \
#     fast_dev_run=False \
#     ++wandb.mode=online \
#     ++wandb.run_name=$EXP_NAME \
#     ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
#     augmentations=$AUG \
#     optimizer.lr=$LR \
#     space=euclidean \
#     model=vit \
#     training_mode=supervised \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     optimizer.warmup_epochs=3 \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=5 \

# # Spherical ViT
# python main.py experiment=SphViT_RegCovariance${TAG} \
#     fast_dev_run=False \
#     model=vit \
#     space=spherical \
#     augmentations=oct_heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     optimizer.regularization=covariance \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

# PRETRAINED_EXPERIMENT="SphViT_RegCovariance${TAG}"
# EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
# python  main.py \
#     experiment=$PRETRAINED_EXPERIMENT \
#     fast_dev_run=False \
#     ++wandb.mode=online \
#     ++wandb.run_name=$EXP_NAME \
#     ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
#     augmentations=$AUG \
#     optimizer.lr=$LR \
#     space=spherical \
#     model=vit \
#     training_mode=supervised \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     optimizer.warmup_epochs=3 \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=5 \

# Hyperbolic ViT
python main.py experiment=HypViT_RegCovariance${TAG} \
    fast_dev_run=False \
    model=vit \
    space=hyperbolic \
    augmentations=oct_heavy \
    training_mode=contrastive \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=$WEIGHTDECAY \
    optimizer.regularization=covariance \
    trainer.epochs=300 \
    optimizer.warmup_epochs=15 \
    trainer.early_stopping_patience=null \

PRETRAINED_EXPERIMENT="HypViT_RegCovariance${TAG}"
EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
python  main.py \
    experiment=$PRETRAINED_EXPERIMENT \
    fast_dev_run=False \
    ++wandb.mode=online \
    ++wandb.run_name=$EXP_NAME \
    ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
    augmentations=$AUG \
    optimizer.lr=$LR \
    space=hyperbolic \
    model=vit \
    training_mode=supervised \
    optimizer.weight_decay=$WEIGHTDECAY \
    optimizer.warmup_epochs=3 \
    trainer.epochs=100 \
    trainer.early_stopping_patience=5 \


# GROMOV-WASSERSTEIN REGULARIZATION
echo " Starting Gromov-Wasserstein Regularization..."

# Hyperbolic ViT
python main.py experiment=HypViT_RegGW${TAG} \
    fast_dev_run=False \
    model=vit \
    space=hyperbolic \
    augmentations=oct_heavy \
    training_mode=contrastive \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=$WEIGHTDECAY \
    optimizer.regularization=gw \
    trainer.epochs=300 \
    optimizer.warmup_epochs=15 \
    trainer.early_stopping_patience=null \

PRETRAINED_EXPERIMENT="HypViT_RegGW${TAG}"
EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
python  main.py \
    experiment=$PRETRAINED_EXPERIMENT \
    fast_dev_run=False \
    ++wandb.mode=online \
    ++wandb.run_name=$EXP_NAME \
    ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
    augmentations=$AUG \
    optimizer.lr=$LR \
    space=hyperbolic \
    model=vit \
    training_mode=supervised \
    optimizer.weight_decay=$WEIGHTDECAY \
    optimizer.warmup_epochs=3 \
    trainer.epochs=100 \
    trainer.early_stopping_patience=5 \

echo "✅ Experiment Suite finished."

python -m experiments.regularization.run_evaluation_regularization