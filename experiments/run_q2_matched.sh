#!/bin/bash
# run_q2_matched.sh — matched-protocol 3-way decomposition comparison
# Same Tree-VAE, same hyperparameters, ONLY the decomposition differs.
#
# Usage:
#   DIR=/path/to/workdir PY=python bash run_q2_matched.sh
# Expects, under $DIR:
#   data_fiedler/ data_brics/ data_jt/   (preprocessed with preprocess_fast.py --method {fiedler,brics,jt})
#   train_spectral.py on the PYTHONPATH (copy from ../src/)
set -u
DIR=${DIR:-$(pwd)}                 # working directory (default: current dir)
PY=${PY:-python}                   # python interpreter (default: python on PATH)
cd "$DIR"
mkdir -p q2_exp logs

EPOCHS=${EPOCHS:-50}
COMMON="--vocab_size 5000 --latent_dim 128 --hidden_dim 450 --epochs $EPOCHS --batch_size 32 --lr 0.001 --kl_max 0.01 --kl_warmup 10 --mmd_weight 1.0 --prop_weight 0.5 --num_workers 4 --seed 42"

train () {
  local method=$1 gpu=$2
  echo "[$(date +%T)] START $method on GPU$gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY train_spectral.py \
    --data_dir data_$method --output_dir q2_exp --run_name Q2_$method \
    $COMMON > logs/q2_train_$method.log 2>&1
  echo "[$(date +%T)] DONE  $method"
}

# GPU0: fiedler then jt ; GPU1: brics (parallel)
( train fiedler 0; train jt 0 ) &
P0=$!
( train brics 1 ) &
P1=$!
wait $P0 $P1
echo "[$(date +%T)] ALL TRAINING DONE"
touch q2_exp/.train_done
