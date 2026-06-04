# SpectralMol

Fiedler-BFS molecular fragment decomposition with proof-of-concept Tree-VAE generative validation.

## Key Results

- **100% decomposition coverage** on all 250,000 ZINC-250K molecules (including bridged/spiro ring systems)
- **91.4% vs 7.1%** fragment sanitization success over random bisection (5 seeds)
- **86.2% ± 1.1%** exact SMILES reconstruction (99.2% of failures are stereo-only)
- FCD diagnostic: decomposition contributes ΔFCD = 0.009 (98.9% of gap from generative model)
- v2 Tree-VAE: QED = 0.603, SA = 2.70, 99.6% Lipinski compliance

## Setup

```bash
pip install torch rdkit scipy fcd_torch
```

## Repository Structure

```
fiedler_decomp_v2.py          # Core: Fiedler-BFS decomposition + v2 assembler
data_preprocessing_v2.py      # Dataset preprocessing
spectral_mol.py               # Tree-VAE model
train_spectral.py             # Training
eval_spectral.py              # Evaluation
tree_decoder.py               # Fragment assembler (v2)
metrics.py                    # Generation metrics

run_v2_train.sh               # Full training pipeline

eval_exact_recon.py           # Exact SMILES reconstruction experiment
fcd_decomp_diagnostic.py      # FCD gap diagnostic
eval_before_baseline.py       # Latent optimization baseline
compare_brics.py              # BRICS comparison
compare_decomposition_multiseed.py  # Decomposition ablation (5 seeds)

eval_results_v2/              # All evaluation results (JSON)
data/                         # ZINC-250K split files (download separately)
```

## Quickstart

```bash
# 1. Preprocess data
python data_preprocessing_v2.py --src_dir ./data --data_dir ./data_full_v2

# 2. Train
bash run_v2_train.sh

# 3. Evaluate
python eval_spectral.py \
    --checkpoint experiments_v2/E1_v2_full/best_model.pt \
    --data_dir data_full_v2 --n_samples 10000 --temperature 1.0

# 4. Decomposition ablation
python compare_decomposition_multiseed.py
python fcd_decomp_diagnostic.py
```

## ZINC-250K Data

Download from the [JT-VAE repository](https://github.com/wengong-jin/icml18-jtnn/tree/master/data/zinc) and place `zinc_train.txt` / `zinc_val.txt` in `./data/`.
