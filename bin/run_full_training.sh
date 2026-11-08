#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN MULTIPLE EXPERIMENT -----------------

echo "🚀 Starting Experiment Suite..."

# Fixed Weight Decay
WEIGHTDECAY="1e-4"

### ----- Supervised End-to-End -----
# SupervisedE2E
python main.py experiment=SupervisedE2E_Normal_bias \
    fast_dev_run=False \
    model=vit \
    space=euclidean \
    augmentations=normal \
    training_mode=supervised \
    stage_name=end-to-end \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=$WEIGHTDECAY \
    trainer.epochs=300 \
    optimizer.warmup_epochs=30 \

# ## ----- Contrastive Pretraining -----


# # Euclidean ViT
# python main.py experiment=EucViT_Heavy_DotProduct \
#     fast_dev_run=False \
#     model=vit \
#     space=euclidean \
#     augmentations=heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

<<<<<<< HEAD
# python main.py experiment=EucViT \
=======

# Euclidean ViT
python main.py experiment=EucViT_OCTHeavy_DotProduct \
    fast_dev_run=False \
    model=vit \
    space=euclidean \
    augmentations=oct_heavy \
    training_mode=contrastive \
    optimizer.lr=1e-4 \
    optimizer.weight_decay=$WEIGHTDECAY \
    trainer.epochs=300 \
    optimizer.warmup_epochs=15 \
    trainer.early_stopping_patience=null \
    
WEIGHTDECAY="1e-4"
AUG="normal"
LR="1e-3"
PRETRAINED_EXPERIMENT="EucViT_OCTHeavy_DotProduct"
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

# python main.py experiment=EucViT_OCTHeavy_DotProduct \
>>>>>>> origin/category_discovery
#     fast_dev_run=False \
#     model=vit \
#     space=euclidean \
#     augmentations=oct_heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

# Spherical ViT
# python main.py experiment=SphViT_Heavy \
#     fast_dev_run=False \
#     model=vit \
#     space=spherical \
#     augmentations=heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

# python main.py experiment=SphViT_OCTHeavy \
#     fast_dev_run=False \
#     model=vit \
#     space=spherical \
#     augmentations=oct_heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

# # Hyperbolic ViT
# python main.py experiment=HypViT_Heavy \
#     fast_dev_run=False \
#     model=vit \
#     space=hyperbolic \
#     augmentations=heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \

# python main.py experiment=HypViT_OCTHeavy \
#     fast_dev_run=False \
#     model=vit \
#     space=hyperbolic \
#     augmentations=oct_heavy \
#     training_mode=contrastive \
#     optimizer.lr=1e-4 \
#     optimizer.weight_decay=$WEIGHTDECAY \
#     trainer.epochs=300 \
#     optimizer.warmup_epochs=15 \
#     trainer.early_stopping_patience=null \


# ### ----- Linear Evaluation -----

# # EucViT_Heavy
# PRETRAINED_EXPERIMENT="EucViT_Heavy_DotProduct"

# SPACES=("euclidean")
# AUGMENTATIONS=("normal" "oct_normal")
# LEARNINGRATE=("1e-3" "1e-4" "1e-5")

# for SPACE in "${SPACES[@]}"; do
#     for AUG in "${AUGMENTATIONS[@]}"; do
#         for LR in "${LEARNINGRATE[@]}"; do
#             EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
            
#             echo "------------------------------------------------"
#             echo "⚡ Running: $EXP_NAME"
#             echo "------------------------------------------------"


#             # Parameters
#             CMD="python main.py \
#                 experiment=$PRETRAINED_EXPERIMENT \
#                 ++fast_dev_run=False \
#                 ++wandb.mode=online \
#                 ++wandb.run_name=$EXP_NAME \
#                 ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
#                 space=$SPACE \
#                 augmentations=$AUG \
#                 training_mode=supervised \
#                 trainer.eval_frequency=5 \
#                 trainer.epochs=100 \
#                 trainer.early_stopping_patience=15 \
#                 optimizer.warmup_epochs=10 \
#                 optimizer.lr=$LR \
#                 optimizer.weight_decay=$WEIGHTDECAY"\

                

#             eval $CMD

#             echo -e "✅ Finished: $EXP_NAME\n"
            
#         done
#     done
# done

# # EucViT_OCTHeavy
# PRETRAINED_EXPERIMENT="EucViT_OCTHeavy_DotProduct"

# SPACES=("euclidean")
# AUGMENTATIONS=("normal" "oct_normal")
# LEARNINGRATE=("1e-3" "1e-4" "1e-5")

# for SPACE in "${SPACES[@]}"; do
#     for AUG in "${AUGMENTATIONS[@]}"; do
#         for LR in "${LEARNINGRATE[@]}"; do
#             EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
            
#             echo "------------------------------------------------"
#             echo "⚡ Running: $EXP_NAME"
#             echo "------------------------------------------------"


#             # Parameters
#             CMD="python main.py \
#                 experiment=$PRETRAINED_EXPERIMENT \
#                 ++fast_dev_run=False \
#                 ++wandb.mode=online \
#                 ++wandb.run_name=$EXP_NAME \
#                 ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
#                 space=$SPACE \
#                 augmentations=$AUG \
#                 training_mode=supervised \
#                 trainer.eval_frequency=5 \
#                 trainer.epochs=100 \
#                 trainer.early_stopping_patience=15 \
#                 optimizer.warmup_epochs=10 \
#                 optimizer.lr=$LR \
#                 optimizer.weight_decay=$WEIGHTDECAY"\

                

#             eval $CMD

#             echo -e "✅ Finished: $EXP_NAME\n"
            
#         done
#     done
# done
        

# # SphViT_Heavy
# PRETRAINED_EXPERIMENT="SphViT_Heavy"

# SPACES=("spherical")
# AUGMENTATIONS=("normal" "oct_normal")
# LEARNINGRATE=("1e-3" "1e-4" "1e-5")

# for SPACE in "${SPACES[@]}"; do
#     for AUG in "${AUGMENTATIONS[@]}"; do
#         for LR in "${LEARNINGRATE[@]}"; do
#             EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
            
#             echo "------------------------------------------------"
#             echo "⚡ Running: $EXP_NAME"
#             echo "------------------------------------------------"


#             # Parameters
#             CMD="python main.py \
#                 experiment=$PRETRAINED_EXPERIMENT \
#                 ++fast_dev_run=False \
#                 ++wandb.mode=online \
#                 ++wandb.run_name=$EXP_NAME \
#                 ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
#                 space=$SPACE \
#                 augmentations=$AUG \
#                 training_mode=supervised \
#                 trainer.eval_frequency=5 \
#                 trainer.epochs=100 \
#                 trainer.early_stopping_patience=15 \
#                 optimizer.warmup_epochs=10 \
#                 optimizer.lr=$LR \
#                 optimizer.weight_decay=$WEIGHTDECAY"\

                

#             eval $CMD

#             echo -e "✅ Finished: $EXP_NAME\n"
            
#         done
#     done
# done
        
# # SphViT_OCTHeavy
# PRETRAINED_EXPERIMENT="SphViT_OCTHeavy"

# SPACES=("spherical")
# AUGMENTATIONS=("normal" "oct_normal")
# LEARNINGRATE=("1e-3" "1e-4" "1e-5")

# for SPACE in "${SPACES[@]}"; do
#     for AUG in "${AUGMENTATIONS[@]}"; do
#         for LR in "${LEARNINGRATE[@]}"; do
#             EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
            
#             echo "------------------------------------------------"
#             echo "⚡ Running: $EXP_NAME"
#             echo "------------------------------------------------"


#             # Parameters
#             CMD="python main.py \
#                 experiment=$PRETRAINED_EXPERIMENT \
#                 ++fast_dev_run=False \
#                 ++wandb.mode=online \
#                 ++wandb.run_name=$EXP_NAME \
#                 ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
#                 space=$SPACE \
#                 augmentations=$AUG \
#                 training_mode=supervised \
#                 trainer.eval_frequency=5 \
#                 trainer.epochs=100 \
#                 trainer.early_stopping_patience=15 \
#                 optimizer.warmup_epochs=10 \
#                 optimizer.lr=$LR \
#                 optimizer.weight_decay=$WEIGHTDECAY"\

                

#             eval $CMD

#             echo -e "✅ Finished: $EXP_NAME\n"
            
#         done
#     done
# done



# # HypViT_Heavy
# PRETRAINED_EXPERIMENT="HypViT_Heavy"

# SPACES=("hyperbolic")
# AUGMENTATIONS=("normal" "oct_normal")
# LEARNINGRATE=("1e-3" "1e-4" "1e-5")
# RIEMANNIAN=("False" "True")

# for SPACE in "${SPACES[@]}"; do
#     for AUG in "${AUGMENTATIONS[@]}"; do
#         for LR in "${LEARNINGRATE[@]}"; do
#             for RIEMAN in "${RIEMANNIAN[@]}"; do
#                 EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
                
#                 if [ "$RIEMAN" == "True" ]; then
#                     EXP_NAME="${EXP_NAME}_RIEMANNIAN"
#                 fi

#                 echo "------------------------------------------------"
#                 echo "⚡ Running: $EXP_NAME"
#                 echo "------------------------------------------------"


#                 # Parameters
#                 CMD="python main.py \
#                     experiment=$PRETRAINED_EXPERIMENT \
#                     ++fast_dev_run=False \
#                     ++wandb.mode=online \
#                     ++wandb.run_name=$EXP_NAME \
#                     ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
#                     space=$SPACE \
#                     augmentations=$AUG \
#                     training_mode=supervised \
#                     trainer.eval_frequency=5 \
#                     trainer.epochs=100 \
#                     trainer.early_stopping_patience=15 \
#                     optimizer.warmup_epochs=10 \
#                     optimizer.lr=$LR \
#                     optimizer.riemannian=$RIEMAN \
#                     optimizer.weight_decay=$WEIGHTDECAY"\

                    

#                 eval $CMD

#                 echo -e "✅ Finished: $EXP_NAME\n"
#             done
#         done
#     done
# done

# # HypViT_OCTHeavy
# PRETRAINED_EXPERIMENT="HypViT_OCTHeavy"

# SPACES=("hyperbolic")
# AUGMENTATIONS=("normal" "oct_normal")
# LEARNINGRATE=("1e-3" "1e-4" "1e-5")

# for SPACE in "${SPACES[@]}"; do
#     for AUG in "${AUGMENTATIONS[@]}"; do
#         for LR in "${LEARNINGRATE[@]}"; do
#             for RIEMAN in "${RIEMANNIAN[@]}"; do
#                 EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}"
#                 if [ "$RIEMAN" == "True" ]; then
#                     EXP_NAME="${EXP_NAME}_RIEMANNIAN"
#                 fi
                
#                 echo "------------------------------------------------"
#                 echo "⚡ Running: $EXP_NAME"
#                 echo "------------------------------------------------"


#                 # Parameters
#                 CMD="python main.py \
#                     experiment=$PRETRAINED_EXPERIMENT \
#                     ++fast_dev_run=False \
#                     ++wandb.mode=online \
#                     ++wandb.run_name=$EXP_NAME \
#                     ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval \
#                     space=$SPACE \
#                     augmentations=$AUG \
#                     training_mode=supervised \
#                     trainer.eval_frequency=5 \
#                     trainer.epochs=100 \
#                     trainer.early_stopping_patience=15 \
#                     optimizer.warmup_epochs=10 \
#                     optimizer.lr=$LR \
#                     optimizer.riemannian=$RIEMAN \
#                     optimizer.weight_decay=$WEIGHTDECAY"\
                    

                    

#                 eval $CMD

#                 echo -e "✅ Finished: $EXP_NAME\n"
#             done
#         done
#     done
# done
