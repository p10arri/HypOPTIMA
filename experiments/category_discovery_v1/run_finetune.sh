#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN EXPERIMENT ON BEST PERFORMING MODEL -----------------

echo "🚀 Starting Experiment Suite..."


echo " Starting Category Discovery Finetune Experiment Suite..."

# python -m experiments.category_discovery_v1.run_finetune \
#     experiment=HypViT_CD \
#     fast_dev_run=False \
#     model=vit \
#     space=hyperbolic \
#     optimizer.lr=1e-4 \
#     optimizer.riemannian=False \
#     trainer.early_stopping_patience=null\
#     +loss.temperature=1.0 \
#     +loss.sup_con_weight=0.35 \
#     +loss.n_views=2 \
#     +loss.hyper_start_epoch=0 \
#     +loss.hyper_end_epoch=200 \
#     +loss.hyper_max_weight=1.0 \
#     +loss.contrast_unlabel_only=False \
#     +model.grad_from_block=null \
#     +model.mlp_projector=True \
#     +model.mlp_dim=256 \
#     +model.head_hidden_dim=2048 \
#     +model.head_n_layers=3 \

python -m experiments.category_discovery_v1.run_finetune \
    experiment=HypViT_Kermany \
    fast_dev_run=False \
    model=vit \
    space=hyperbolic \
    optimizer.lr=1e-4 \
    optimizer.riemannian=False \
    trainer.early_stopping_patience=null\
    +loss.temperature=1.0 \
    +loss.sup_con_weight=0.35 \
    +loss.n_views=2 \
    +loss.hyper_start_epoch=60 \
    +loss.hyper_end_epoch=250 \
    +loss.hyper_max_weight=0.7 \
    +loss.contrast_unlabel_only=False \
    +model.grad_from_block=null \
    +model.mlp_projector=True \
    +model.mlp_dim=256 \
    +model.head_hidden_dim=2048 \
    +model.head_n_layers=3 \

# python -m experiments.category_discovery_v1.run_finetune \
#     experiment=EucViT_CD \
#     fast_dev_run=False \
#     model=vit \
#     space=euclidean \
#     optimizer.lr=1e-4 \
#     optimizer.riemannian=False \
#     trainer.early_stopping_patience=null\
#     +loss.temperature=1.0 \
#     +loss.sup_con_weight=0.35 \
#     +loss.n_views=2 \
#     +loss.hyper_start_epoch=0 \
#     +loss.hyper_end_epoch=200 \
#     +loss.hyper_max_weight=1.0 \
#     +loss.contrast_unlabel_only=False \
#     +model.grad_from_block=null \
#     +model.mlp_projector=True \
#     +model.mlp_dim=256 \
#     +model.head_hidden_dim=2048 \
#     +model.head_n_layers=3 \

# python -m experiments.category_discovery_v1.run_finetune \
#     experiment=SphViT_CD \
#     fast_dev_run=False \
#     model=vit \
#     space=spherical \
#     optimizer.lr=1e-4 \
#     optimizer.riemannian=False \
#     trainer.early_stopping_patience=null\
#     +loss.temperature=1.0 \
#     +loss.sup_con_weight=0.35 \
#     +loss.n_views=2 \
#     +loss.hyper_start_epoch=0 \
#     +loss.hyper_end_epoch=200 \
#     +loss.hyper_max_weight=1.0 \
#     +loss.contrast_unlabel_only=False \
#     +model.grad_from_block=null \
#     +model.mlp_projector=True \
#     +model.mlp_dim=256 \
#     +model.head_hidden_dim=2048 \
#     +model.head_n_layers=3 \