#!/bin/bash

# Exit immediately if a command fails
set -e

### ----------------- RUN MULTIPLE EXPERIMENT -----------------

echo "🚀 Starting Experiment Suite..."

# Configurations
SPACES=("spherical" "hyperbolic")
AUGMENTATIONS=("oct_heavy")
MODES=("contrastive")

LEARNINGRATE=("1e-2" "1e-3" "1e-4")
WEIGHTDECAY=("0" "1e-4" "1e-2")

# ---- All combinations ----
# SPACES=("euclidean" "spherical" "hyperbolic")
# AUGMENTATIONS=("normal" "heavy" "oct_normal" "oct_heavy")
# MODES=("supervised" "contrastive")


for SPACE in "${SPACES[@]}"; do
    for AUG in "${AUGMENTATIONS[@]}"; do
        for MODE in "${MODES[@]}"; do
            for LR in "${LEARNINGRATE[@]}"; do
                for WD in "${WEIGHTDECAY[@]}"; do
                    EXP_NAME="${SPACE}_${AUG}_LR${LR}_WD${WD}"
                    
                    echo "------------------------------------------------"
                    echo "⚡ Running: $EXP_NAME"
                    echo "------------------------------------------------"

                    # Parameters
                    CMD="python main.py \
                        experiment=$EXP_NAME \
                        ++fast_dev_run=False \
                        ++wandb.mode=online \
                        space=$SPACE \
                        augmentations=$AUG \
                        training_mode=$MODE \
                        trainer.eval_frequency=5 \
                        optimizer.lr=$LR \
                        optimizer.weight_decay=$WD"

                    eval $CMD

                    echo -e "✅ Finished: $EXP_NAME\n"
                done
            done
        done
    done
done

echo "🎉 All experiments completed successfully!"