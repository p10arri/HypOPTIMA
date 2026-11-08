#!/bin/bash

# Exit immediately if a command fails
set -e


echo "🚀 Starting Linear Evaluation Experiment Suite..."
echo "Linear evaluate Euclidean Classification Head on Spherical and Hyperbolic"

# Fixed Weight Decay
WEIGHTDECAY="1e-4"
AUG="normal"
LR="1e-3"

# Spherical ViT
PRETRAINED_EXPERIMENT="SphViT_OCTHeavy"
EXP_NAME="${PRETRAINED_EXPERIMENT}_Euclidean_LINEVAL_${AUG}_LR${LR}"
python  main.py \
    experiment=$PRETRAINED_EXPERIMENT \
    fast_dev_run=False \
    ++wandb.mode=online \
    ++wandb.run_name=$EXP_NAME \
    ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
    augmentations=$AUG \
    optimizer.lr=$LR \
    space=euclidean \
    model=vit \
    training_mode=supervised \
    optimizer.weight_decay=$WEIGHTDECAY \
    optimizer.regularization=null \
    optimizer.warmup_epochs=10 \
    trainer.epochs=100 \
    optimizer.warmup_epochs=15 \
    trainer.early_stopping_patience=null \

# Hyperbolic ViT
PRETRAINED_EXPERIMENT="HypViT_OCTHeavy"
EXP_NAME="${PRETRAINED_EXPERIMENT}_Euclidean_LINEVAL_${AUG}_LR${LR}"
python  main.py \
    experiment=$PRETRAINED_EXPERIMENT \
    fast_dev_run=False \
    ++wandb.mode=online \
    ++wandb.run_name=$EXP_NAME \
    ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
    augmentations=$AUG \
    optimizer.lr=$LR \
    space=euclidean \
    model=vit \
    training_mode=supervised \
    optimizer.weight_decay=$WEIGHTDECAY \
    optimizer.regularization=null \
    optimizer.warmup_epochs=10 \
    trainer.epochs=100 \
    optimizer.warmup_epochs=15 \
    trainer.early_stopping_patience=null \

<<<<<<< HEAD
PRETRAINED_EXPERIMENT="EucViT_OCTHeavy"
EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
python  main.py \
    experiment=$PRETRAINED_EXPERIMENT \
    fast_dev_run=False \
    ++wandb.mode=online \
    ++wandb.run_name=$EXP_NAME \
    ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
    augmentations=$AUG \
    optimizer.lr=$LR \
    space=euclidean \
    model=vit \
    training_mode=supervised \
    optimizer.weight_decay=$WEIGHTDECAY \
    optimizer.regularization=null \
    optimizer.warmup_epochs=10 \
    trainer.epochs=100 \
    optimizer.warmup_epochs=15 \
    trainer.early_stopping_patience=null \

=======
>>>>>>> origin/category_discovery
python -m experiments.euclidean_classifier.run_evaluation_euclidean_classifier