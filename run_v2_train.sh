#!/bin/bash
# run_v2_train.sh
# Full pipeline for SpectralMol v2 (fixed assembler).
# Upload fiedler_decomp_v2.py, data_preprocessing_v2.py, tree_decoder.py first,
# then run:  bash run_v2_train.sh
#
# Outputs:
#   data_full_v2/         - new vocabulary + preprocessed data
#   experiments_v2/E1/    - trained checkpoint
#   eval_results_v2/      - evaluation results with real FCD

set -e

CONDA="/media/jiuzhang/sda/conda/bin/conda"
ENV="pytorch_env"
DIR="$HOME/experiments/fbst_vae"
DATA_V2="$DIR/data_full_v2"
SRC_DATA="$DIR/data_full"          # existing zinc_train.txt / zinc_val.txt
EXP_DIR="$DIR/experiments_v2"
EVAL_DIR="$DIR/eval_results_v2"
LOG_DIR="$DIR/logs_v2"
PYTHON="/media/jiuzhang/sda/conda/envs/$ENV/bin/python"
EPOCHS=50
BSIZE=32
WORKERS=4
SEED=42

eval "$($CONDA shell.bash hook)"
conda activate $ENV

mkdir -p "$DATA_V2" "$EXP_DIR" "$EVAL_DIR" "$LOG_DIR"
cd "$DIR"

echo "=============================================="
echo " SpectralMol v2 — Fixed Assembler Pipeline"
echo " GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " Date: $(date)"
echo "=============================================="

# ── Step 1: Preprocess data with v2 decomposition ──────────────────────────
echo ""
echo ">>> Step 1: Building v2 vocabulary and dataset ..."
if [ -f "$DATA_V2/train.pt" ] && [ -f "$DATA_V2/vocab.json" ]; then
    echo "    (cached — skipping)"
else
    $PYTHON "$DIR/data_preprocessing_v2.py" \
        --src_dir "$SRC_DATA" \
        --data_dir "$DATA_V2" \
        --max_atoms 12 \
        --min_freq 2 \
        --max_vocab 5000 \
        2>&1 | tee "$LOG_DIR/preprocess_v2.log"
fi
echo ">>> Step 1 complete."

# ── Step 2: Train E1 (full model) ──────────────────────────────────────────
echo ""
echo ">>> Step 2: Training E1 (full SpectralMol) ..."
$PYTHON "$DIR/train_spectral.py" \
    --data_dir "$DATA_V2" \
    --output_dir "$EXP_DIR" \
    --run_name "E1_v2_full" \
    --vocab_size 5000 \
    --latent_dim 128 \
    --hidden_dim 450 \
    --epochs $EPOCHS \
    --batch_size $BSIZE \
    --lr 0.001 \
    --kl_max 0.01 \
    --kl_warmup 10 \
    --mmd_weight 1.0 \
    --prop_weight 0.5 \
    --num_workers $WORKERS \
    --seed $SEED \
    2>&1 | tee "$LOG_DIR/train_E1_v2.log"
echo ">>> Step 2 complete."

# ── Step 3: Train ablations ────────────────────────────────────────────────
echo ""
echo ">>> Step 3: Training E2 (no conditioning) ..."
$PYTHON "$DIR/train_spectral.py" \
    --data_dir "$DATA_V2" \
    --output_dir "$EXP_DIR" \
    --run_name "E2_v2_no_cond" \
    --vocab_size 5000 --latent_dim 128 --hidden_dim 450 \
    --epochs $EPOCHS --batch_size $BSIZE --lr 0.001 \
    --kl_max 0.01 --kl_warmup 10 --mmd_weight 1.0 --prop_weight 0.5 \
    --num_workers $WORKERS --seed $SEED --no_cond \
    2>&1 | tee "$LOG_DIR/train_E2_v2.log"

echo ">>> Step 3b: Training E3 (no MMD) ..."
$PYTHON "$DIR/train_spectral.py" \
    --data_dir "$DATA_V2" \
    --output_dir "$EXP_DIR" \
    --run_name "E3_v2_no_mmd" \
    --vocab_size 5000 --latent_dim 128 --hidden_dim 450 \
    --epochs $EPOCHS --batch_size $BSIZE --lr 0.001 \
    --kl_max 0.01 --kl_warmup 10 --mmd_weight 1.0 --prop_weight 0.5 \
    --num_workers $WORKERS --seed $SEED --no_mmd \
    2>&1 | tee "$LOG_DIR/train_E3_v2.log"

echo ">>> Step 3c: Training E4 (small latent d=56) ..."
$PYTHON "$DIR/train_spectral.py" \
    --data_dir "$DATA_V2" \
    --output_dir "$EXP_DIR" \
    --run_name "E4_v2_small_latent" \
    --vocab_size 5000 --latent_dim 56 --hidden_dim 450 \
    --epochs $EPOCHS --batch_size $BSIZE --lr 0.001 \
    --kl_max 0.01 --kl_warmup 10 --mmd_weight 1.0 --prop_weight 0.5 \
    --num_workers $WORKERS --seed $SEED \
    2>&1 | tee "$LOG_DIR/train_E4_v2.log"

# ── Step 4: Evaluate all runs ──────────────────────────────────────────────
echo ""
echo ">>> Step 4: Evaluating all runs ..."
for name in E1_v2_full E2_v2_no_cond E3_v2_no_mmd E4_v2_small_latent; do
    ckpt="$EXP_DIR/$name/best_model.pt"
    if [ ! -f "$ckpt" ]; then
        echo "    SKIP $name (no checkpoint)"
        continue
    fi
    echo "    Evaluating $name ..."
    for tau in 1.0 2.0; do
        $PYTHON "$DIR/eval_spectral.py" \
            --checkpoint "$ckpt" \
            --data_dir "$DATA_V2" \
            --output_dir "$EVAL_DIR" \
            --run_name "${name}_tau${tau}" \
            --n_samples 10000 \
            --temperature $tau \
            --seed $SEED \
            2>&1 | tee "$LOG_DIR/eval_${name}_tau${tau}.log"
    done
done

# ── Step 5: Compute real FCD ────────────────────────────────────────────────
echo ""
echo ">>> Step 5: Computing real FCD ..."
$PYTHON "$DIR/compute_real_fcd.py" \
    2>&1 | tee "$LOG_DIR/fcd_v2.log"

# ── Step 6: Collect results ────────────────────────────────────────────────
echo ""
echo ">>> Step 6: Collecting results ..."
$PYTHON "$DIR/collect_results.py" --eval_dir "$EVAL_DIR" \
    2>&1 | tee "$LOG_DIR/collect_v2.log"

echo ""
echo "=============================================="
echo " All done! Check $EVAL_DIR for results."
echo "=============================================="
