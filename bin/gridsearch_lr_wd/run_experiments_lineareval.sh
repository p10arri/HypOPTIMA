#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN MULTIPLE EXPERIMENT -----------------

echo "🚀 Starting Experiment Suite..."

# Configurations
SPACES=("euclidean")
AUGMENTATIONS=("normal" "oct_normal")
MODES=("supervised")

LEARNINGRATE=("1e-3" "5e-4" "1e-4")
WEIGHTDECAY=("0.05" "1e-4" "1e-2")

PRETRAINED_EXPERIMENT="euclidean_oct_heavy_LR1e-4_WD0"
PRETRAINED_PATH="results/${PRETRAINED_EXPERIMENT}/pretrain/models/best_model.pt"
# ---- All combinations ----
# SPACES=("euclidean" "spherical" "hyperbolic")
# AUGMENTATIONS=("normal" "heavy" "oct_normal")
# MODES=("supervised" "contrastive")
# SKIP_HEADS=("False" "True")


for SPACE in "${SPACES[@]}"; do
    for AUG in "${AUGMENTATIONS[@]}"; do
        for MODE in "${MODES[@]}"; do
            for LR in "${LEARNINGRATE[@]}"; do
                for WD in "${WEIGHTDECAY[@]}"; do
                    EXP_NAME="${PRETRAINED_EXPERIMENT}_LINEVAL_${AUG}_LR${LR}_WD${WD}"
                    
                    echo "------------------------------------------------"
                    echo "⚡ Running: $EXP_NAME"
                    echo "------------------------------------------------"

                    # Parameters
                    CMD="python main.py \
                        experiment=$PRETRAINED_EXPERIMENT \
                        ++fast_dev_run=False \
                        ++wandb.mode=online \
                        ++wandb.run_name=$EXP_NAME \
                        ++hydra.run.dir=results/$PRETRAINED_EXPERIMENT/$EXP_NAME/linear_eval
                        space=$SPACE \
                        augmentations=$AUG \
                        training_mode=$MODE \
                        trainer.eval_frequency=5 \
                        trainer.epochs=100 \
                        trainer.early_stopping_patience=5 \
                        optimizer.warmup_epochs=3 \
                        optimizer.lr=$LR \
                        optimizer.weight_decay=$WD"\

                        

                    eval $CMD

                    echo -e "✅ Finished: $EXP_NAME\n"
                done
            done
        done
    done
done

echo "🎉 All experiments completed successfully!"