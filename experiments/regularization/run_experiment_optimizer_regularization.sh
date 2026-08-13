#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN EXPERIMENT ON BEST PERFORMING MODEL -----------------




# ## OPTIMIZER
# echo "🚀 Starting Optimizer Experiment Suite..."
# # Hyperbolic ViT only applied in the classification head
# AUG="normal"
# LR="1e-3"
# WEIGHTDECAY="1e-4"

# # Hyperbolic ViT
# python main.py experiment=HypViT \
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

# PRETRAINED_EXPERIMENT="HypViT"
# EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}_RiemanAdam"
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
#     optimizer.regularization=False \
#     optimizer.warmup_epochs=10 \
#     optimizer.riemannian=True \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=null \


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
#     optimizer.regularization=False \
#     optimizer.warmup_epochs=10 \
#     optimizer.riemannian=False \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=null \

## REGULARIZATION

# Hyperbolic ViT only applied in the classification head
AUG="normal"
LR="1e-3"

# COVARIANCE REGULARIZATION
echo " Starting Covariance Regularization Experiment Suite..."

# Fixed Weight Decay
WEIGHTDECAY="1e-4"

# # Euclidean ViT
# python main.py experiment=EucViT_RegCovariance \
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

# AUG="normal"
# LR="1e-3"

# PRETRAINED_EXPERIMENT="EucViT_RegCovariance"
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
#     optimizer.regularization=False \
#     optimizer.warmup_epochs=10 \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=null \

# # Spherical ViT
# python main.py experiment=SphViT_RegCovariance \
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

# AUG="normal"
# LR="1e-3"

# PRETRAINED_EXPERIMENT="SphViT_RegCovariance"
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
#     optimizer.regularization=False \
#     optimizer.warmup_epochs=10 \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=null \

# # Hyperbolic ViT
# python main.py experiment=HypViT_RegCovariance \
#     fast_dev_run=False \
#     model=vit \
#     space=hyperbolic \
#     augmentations=oct_heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     optimizer.regularization=covariance \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

# AUG="normal"
# LR="1e-3"

# PRETRAINED_EXPERIMENT="HypViT_RegCovariance"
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
#     optimizer.regularization=False \
#     optimizer.warmup_epochs=10 \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=null \

# # Hyperbolic ViT Riemannian Classifier
# EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}_Riemannian"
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
#     optimizer.regularization=False \
#     optimizer.warmup_epochs=10 \
#     optimizer.riemannian=True \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=null \


# ## GROMOV-WASSERSTEIN REGULARIZATION
# echo " Starting Gromov-Wasserstein Regularization Experiment Suite..."


# # Hyperbolic ViT
# python main.py experiment=HypViT_RegGW \
#     fast_dev_run=False \
#     model=vit \
#     space=hyperbolic \
#     augmentations=oct_heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     optimizer.regularization=gw \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

# AUG="normal"
# LR="1e-3"

# PRETRAINED_EXPERIMENT="HypViT_RegGW"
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
#     optimizer.regularization=False \
#     optimizer.warmup_epochs=10 \
#     trainer.epochs=100 \
#     trainer.early_stopping_patience=null \

## Hyperbolic Linear Evaluation on Spherical and Euclidean heads
PRETRAINED_EXPERIMENT="EucViT_RegCovariance"
EXP_NAME="${PRETRAINED_EXPERIMENT}_HYPERBOLIC_LINEVAL_${AUG}_LR${LR}"
python  main.py \
    experiment=$PRETRAINED_EXPERIMENT \
    fast_dev_run=False \
    ++wandb.mode=online \
    ++wandb.run_name=$EXP_NAME \
    ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/hyp_linear_eval \
    augmentations=$AUG \
    optimizer.lr=$LR \
    space=hyperbolic \
    model=vit \
    training_mode=supervised \
    optimizer.weight_decay=$WEIGHTDECAY \
    optimizer.regularization=False \
    optimizer.warmup_epochs=10 \
    trainer.epochs=100 \
    trainer.early_stopping_patience=null \

PRETRAINED_EXPERIMENT="SphViT_RegCovariance"
EXP_NAME="${PRETRAINED_EXPERIMENT}_HYPERBOLIC_LINEVAL_${AUG}_LR${LR}"
python  main.py \
    experiment=$PRETRAINED_EXPERIMENT \
    fast_dev_run=False \
    ++wandb.mode=online \
    ++wandb.run_name=$EXP_NAME \
    ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/hyp_linear_eval \
    augmentations=$AUG \
    optimizer.lr=$LR \
    space=hyperbolic \
    model=vit \
    training_mode=supervised \
    optimizer.weight_decay=$WEIGHTDECAY \
    optimizer.regularization=False \
    optimizer.warmup_epochs=10 \
    trainer.epochs=100 \
    trainer.early_stopping_patience=null \