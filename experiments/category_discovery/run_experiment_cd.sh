#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN EXPERIMENT ON BEST PERFORMING MODEL -----------------

echo "🚀 Starting Experiment Suite..."


echo " Starting Category Discovery Experiment Suite..."


# Hyperbolic ViT
python -m experiments.category_discovery.main_category_discovery experiment=HypViT_CD_batchsize128 \
    fast_dev_run=False \
    model=vit \
    space=hyperbolic \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=1e-3 \
    optimizer.regularization=False \
    trainer.epochs=300 \
    trainer.resume_from=False \
    optimizer.warmup_epochs=15 \
    trainer.early_stopping_patience=null \
    data.batch_size=128 \
    +loss.lambda_factor=0.65 \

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


