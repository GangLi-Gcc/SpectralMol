# SpectralMol

**Spectral Graph Bisection for Universal Molecular Fragment Decomposition and
Drug-like Molecule Generation.**

SpectralMol decomposes a molecular graph by **recursive spectral (Fiedler-vector)
bisection** — a purely topological, chemistry-rule-free procedure that achieves
**100% decomposition coverage** on 250K drug-like molecules — and generates novel
molecules with a **Tree-VAE** over the resulting fragment trees.

## Highlights

- **Universal decomposition.** Fiedler-BFS bisection covers 100% of ZINC-250K,
  QM9, MOSES, and ChEMBL large/polycyclic subsets (>=99.94% exact reconstruction).
- **Matched-protocol evidence.** Holding the identical Tree-VAE fixed and varying
  *only* the cut-bond set, Fiedler beats BRICS and junction-tree on all four
  generation metrics (FCD 14.41 vs 23.62 vs 30.48 at tau=1.0).
- **Honest reporting.** Weak conditioning and a fragment-vocabulary polarity bias
  are reported as open limitations, not hidden.

## Repository layout

```
SpectralMol/
├── src/                      # core library (flat imports — keep on one PYTHONPATH)
│   ├── fiedler_decomp_v2.py      # recursive Fiedler bisection + fragment assembler
│   ├── decomp_methods.py         # unified decompose(): fiedler / brics / jt
│   ├── spectral_mol.py           # SpectralMol model (property-conditioned Tree-VAE)
│   ├── tree_decoder.py           # GRU BFS tree decoder + Tree->SMILES
│   ├── bfs_vae_full.py           # Tree-LSTM / GNN encoders
│   ├── fiedler_bfs_tree_vae.py   # model wrapper
│   ├── metrics.py                # validity / uniqueness / novelty / FCD / QED / SA
│   ├── train_spectral.py         # training entry point
│   ├── eval_spectral.py          # evaluation entry point
│   ├── data_preprocessing*.py    # ZINC-250K loaders
│   └── preprocess_fast.py        # parallel decomposition -> training corpus
├── experiments/              # analysis / ablation experiment scripts
│   ├── exp_generalization.py     # cross-dataset decomposition coverage
│   ├── exp_interpretability.py   # chemical sense of spectral cuts
│   ├── exp_conditional_q4.py     # robust conditioning metrics (negative result)
│   ├── exp_full_coverage.py      # 250K full-coverage re-check
│   ├── exp_fcd_diag.py           # FCD attribution diagnostic
│   ├── exp_kernel_param.py       # IMQ vs RBF kernel-value analysis
│   ├── exp_runtime.py            # decomposition runtime and scaling
│   ├── exp_vocab_polarity.py     # fragment-vocabulary polarity bias
│   └── run_q2_matched.sh         # matched-protocol 3-way training driver
├── results/                  # exact measured numbers
│   ├── E1_v2_full_tau{1,2}.json  # main results (Fiedler, 10k samples)
│   ├── E{2,3,4}_v2_*.json         # ablations
│   └── analysis/*.json            # all analysis-experiment outputs
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
python -m venv venv && source venv/bin/activate     # or conda
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

`fcd` is optional and only needed for the FCD metric; everything else runs
without it.

## Quick start

**1. Preprocess** — decompose ZINC-250K into a fragment-tree corpus. `--method`
selects the decomposition (`fiedler`, `brics`, or `jt`), which is the only knob
that differs across the matched-protocol study:

```bash
python src/preprocess_fast.py --method fiedler \
    --src_dir data --out_dir data_fiedler \
    --max_atoms 12 --max_vocab 5000 --nproc 8
```

**2. Train** the Tree-VAE (default hyperparameters reproduce the reported runs):

```bash
python src/train_spectral.py \
    --data_dir data_fiedler --output_dir runs --run_name E1_fiedler \
    --vocab_size 5000 --latent_dim 128 --hidden_dim 450 \
    --epochs 50 --batch_size 32 --lr 1e-3 \
    --kl_max 0.01 --kl_warmup 10 --mmd_weight 1.0 --prop_weight 0.5 --seed 42
```

**3. Evaluate** — generate 10,000 molecules and compute all benchmark metrics:

```bash
python src/eval_spectral.py \
    --checkpoint runs/E1_fiedler/best_model.pt \
    --data_dir data_fiedler --output_dir results \
    --run_name E1_v2_full_tau1 --n_samples 10000 --temperature 1.0 --seed 42
```

This writes `results/E1_v2_full_tau1.json` — the file that backs the main-result
numbers below.

**Matched-protocol comparison.** Preprocess all three methods into
`data_{fiedler,brics,jt}/`, then:

```bash
DIR=$PWD PY=python bash experiments/run_q2_matched.sh
```

## Reported numbers

Every value under `results/` is a real measurement. Headline main results
(`E1_v2_full_tau1.json` / `E1_v2_full_tau2.json`):

| Metric      | tau=1.0 | tau=2.0 |
|-------------|---------|---------|
| Validity    | 1.000   | 1.000   |
| Uniq@1k     | 0.874   | 0.834   |
| Novelty     | 0.999   | 0.998   |
| QED (mean)  | 0.603   | 0.631   |
| LogP (mean) | 1.40    | 1.46    |
| SA (mean)   | 2.70    | 2.77    |
| FCD (lower is better) | 14.41 | 13.59 |

## Data

ZINC-250K is not redistributed here (see `.gitignore`). Use the canonical
JT-VAE split (train 220,011 / valid 24,445 / test 5,000); `data_preprocessing.py`
documents the expected layout under `data/`.

## Notes on reproducibility

- Random seed is fixed to 42 throughout.
- Experiments were run on 2x NVIDIA RTX 2080 Ti, PyTorch, RDKit 2023.09.
- The `src/` modules use flat imports; keep `src/` on `PYTHONPATH` (or run from
  inside it) so `experiments/` scripts resolve `decomp_methods`, `spectral_mol`, etc.

## License

MIT — see [LICENSE](LICENSE).
