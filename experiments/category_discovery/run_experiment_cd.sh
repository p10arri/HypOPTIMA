#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN EXPERIMENT ON BEST PERFORMING MODEL -----------------

echo "🚀 Starting Experiment Suite..."


echo " Starting Category Discovery Experiment Suite..."

script_path="experiments/category_discovery/main_category_discovery.py"

# Euclidean ViT
python $script_path experiment=EucViT_CD \
    fast_dev_run=False \
    model=vit \
    space=euclidean \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=1e-4 \
    optimizer.regularization=False \
    trainer.epochs=300 \
    optimizer.warmup_epochs=15 \
    trainer.early_stopping_patience=null \
    +loss.lambda_sup=1.0 \
    +loss.lambda_unsup=1.0 \
