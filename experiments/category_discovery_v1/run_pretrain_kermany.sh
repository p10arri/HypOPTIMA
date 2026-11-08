#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN EXPERIMENT ON BEST PERFORMING MODEL -----------------

echo "🚀 Starting Experiment Suite..."


echo " Starting Kermany Pretraining Experiment Suite..."

# Hyperbolic ViT
python -m experiments.category_discovery_v1.run_pretrain_kermany \
    experiment=HypViT_Kermany \
    fast_dev_run=False \
    model=vit \
    space=hyperbolic \
    augmentations=oct_heavy \
    training_mode=contrastive \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=1e-4 \
    optimizer.warmup_epochs=15 \
    optimizer.riemannian=False \
    trainer.epochs=300 \
    trainer.eval_frequency=15 \
    trainer.early_stopping_patience=null \
    data.num_classes=3 \
