#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN EXPERIMENT ON BEST PERFORMING MODEL -----------------

echo "🚀 Starting Experiment Suite..."


echo " Starting Category Discovery Finetune Experiment Suite..."

python run_finetune_category_discovery.py experiment=HypViT_CD \
    fast_dev_run=True \
    model=vit \
    space=hyperbolic \
    optimizer.lr=1e-4 \
    optimizer.riemannian=False