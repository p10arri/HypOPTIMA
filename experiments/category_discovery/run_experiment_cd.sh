#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN EXPERIMENT ON BEST PERFORMING MODEL -----------------

echo "🚀 Starting Experiment Suite..."


echo " Starting Category Discovery Experiment Suite..."

export CUDA_VISIBLE_DEVICES=2


# # Hyperbolic ViT
# python -m experiments.category_discovery.main_category_discovery experiment=HypViT_CD \
#     fast_dev_run=False \
#     model=vit \
#     space=hyperbolic \
#     optimizer.weight_decay=1e-3 \
#     optimizer.regularization=False \
#     trainer.epochs=300 \
#     trainer.resume_from=False \
#     optimizer.riemannian=True \
#     trainer.early_stopping_patience=null \
#     data.batch_size=128 \
#     optimizer.lr=1e-4 \
#     optimizer.warmup_epochs=15 \
#     +loss.lambda_sup=0.35 \
#     +loss.warmup_teacher_temp_epochs=30 \
#     +loss.memax_weight=1.0 \
#     model.pretrained=False \
#     +loss.teacher_temp=0.04 \
#     +loss.warmup_teacher_temp=0.07 \
#     +trainer.warm_start=True \
#     wandb.notes="'Testing balanced_accuracy_all evaluation + warm start on hyperbolic ViT, Pretrained HypViT OCTHeavy, different augmentation Sup vs Unsup'" \

# Hyperbolic ViT SelEX
python -m experiments.category_discovery.main_category_discovery_v1 experiment=HypSelEx_CD \
    +selex=true \
    fast_dev_run=False \
    model=vit \
    model.pretrained=False \
    space=hyperbolic \
    space.curvature=0.1 \
    data.batch_size=128 \
    data.num_workers=8 \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=1e-3 \
    optimizer.regularization=False \
    optimizer.riemannian=True \
    trainer.epochs=200 \
    +trainer.prototype_extraction_interval=1 \
    trainer.eval_frequency=10 \
    +trainer.hyper_start_epoch=20 \
    +trainer.hyper_end_epoch=120 \
    +trainer.distance=euclidean \
    +trainer.cluster_momentum=0.9 \
    +trainer.strategy=zero_one \
    +trainer.unbalanced=False \
    +loss.temperature=1.0 \
    +loss.sup_con_weight=0.35 \
    +loss.unsupervised_smoothing=1.0 \
    +loss.hyper_max_weight=1.0 \
    +loss.contrast_unlabel_only=False \
    +loss.lambda_sup=0.35 \
    +trainer.warm_start=False \
    wandb.notes="'HypSelEx full: 200ep bs=128 hyperbolic c=0.1, λd ramp 20->120, proto/epoch, momentum=0.9, eval/10ep'"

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


