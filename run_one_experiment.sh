#!/bin/bash

# List of experiments to run
# Format: python main.py experiment=NAME parameter=VALUE


EXP_NAME="SphViTNormal"
echo "🚀 Starting Experiment $EXP_NAME"

python main.py experiment=$EXP_NAME \
    model=vit \
    model.encoder.params.encoder_version="vit_small_patch16_224.augreg_in21k" \
    model.encoder.params.encoder_variant="vit" \
    space=spherical \
    augmentations=normal\
    model.optimizer_params.contrastive.spherical.lr=1e-4 \
    optimizer.weight_decay=1e-4 \

echo "✅ Experiment completed!"

python evaluate.py --experiment=$EXP_NAME

# ----------- EXAMPLES -----------
# Baseline
# python main.py experiment=BaselineViTNormal \
#     model=baseline \
#     model.encoder.params.encoder_version="vit_small_patch16_224.augreg_in21k" \
#     model.encoder.params.encoder_variant="vit" \
#     space=euclidean \
#     augmentations=normal\
#     model.optimizer_params.classification.euclidean.lr=1e-4 \
#     optimizer.weight_decay=1e-4 \

# Spherical
# python main.py experiment=SphViTNormal_v3_BatchNorm1d \
#     model=vit \
#     space=spherical \
#     augmentations=normal\
#     space.thau=0.05\
#     model.optimizer_params.contrastive.spherical.lr_ft=1e-5\
#     eval_frequency=2\
#     grad_clip=0.3\
#     data.num_classes=16\
    

# Hyperbolic
# python main.py experiment=HypViTNormal \
#     model=vit \
#     space=hyperbolic \
#     augmentations=normal\

