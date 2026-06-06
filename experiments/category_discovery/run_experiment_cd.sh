#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN EXPERIMENT ON BEST PERFORMING MODEL -----------------

echo "🚀 Starting Experiment Suite..."


echo " Starting Category Discovery Experiment Suite..."

export CUDA_VISIBLE_DEVICES=2


# Hyperbolic ViT
python -m experiments.category_discovery.main_category_discovery experiment=HypViT_CD_PretrainedHypViT_OCTHeavyInSupervised \
    fast_dev_run=False \
    model=vit \
    space=hyperbolic \
    optimizer.weight_decay=1e-3 \
    optimizer.regularization=False \
    trainer.epochs=300 \
    trainer.resume_from=False \
    optimizer.riemannian=True \
    trainer.early_stopping_patience=null \
    data.batch_size=128 \
    optimizer.lr=1e-4 \
    optimizer.warmup_epochs=15 \
    +loss.lambda_sup=0.35 \
    +loss.warmup_teacher_temp_epochs=30 \
    +loss.memax_weight=1.0 \
    model.pretrained=False \
    +loss.teacher_temp=0.04 \
    +loss.warmup_teacher_temp=0.07 \
    +trainer.warm_start=True \

# # Euclidean ViT
# python -m experiments.category_discovery.main_category_discovery experiment=EucViT_CD \
#     fast_dev_run=False \
#     model=vit \
#     space=euclidean \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=1e-3 \
#     optimizer.regularization=False \
#     trainer.epochs=300 \
#     trainer.resume_from=False \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \
#     +loss.lambda_factor=0.35 \

# # Spherical ViT
# python -m experiments.category_discovery.main_category_discovery experiment=SphViT_CD \
#     fast_dev_run=False \
#     model=vit \
#     space=spherical \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=1e-3 \
#     optimizer.regularization=False \
#     trainer.epochs=300 \
#     trainer.resume_from=False \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \
#     +loss.lambda_factor=0.35 \


