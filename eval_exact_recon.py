"""
eval_exact_recon.py  — Issue 6
=====================================
Compute EXACT SMILES reconstruction rate for decomposition ablation.
Decomposes 5000 ZINC molecules with each method and checks exact SMILES match
after reassembly (v2 assembler), replacing the crude ±15% atom-count proxy.
"""
import os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fiedler_decomp_v2 import decompose_molecule, assemble_fragments
from rdkit import Chem
import numpy as np

DATA_DIR = r'F:\accris\FBST_VAE\data'
OUT_PATH = r'F:\accris\FBST_VAE\eval_results_v2\exact_recon_results.json'

with open(os.path.join(DATA_DIR, 'zinc_train.txt')) as f:
    all_smiles = [l.strip() for l in f if l.strip()]

N_SEEDS = 5
N_MOLS  = 1000  # per seed (5000 total across seeds)

results_by_seed = []
for seed in range(N_SEEDS):
    rng = random.Random(seed)
    sample = rng.sample(all_smiles, min(N_MOLS, len(all_smiles)))

    n_ok = n_fail_decomp = n_fail_assem = 0
    frag_counts = []

    for smi in sample:
        orig_mol = Chem.MolFromSmiles(smi)
        if orig_mol is None:
            n_fail_decomp += 1
            continue
        orig_can = Chem.MolToSmiles(orig_mol, canonical=True)

        frags = decompose_molecule(smi, max_atoms=12)
        if frags is None:
            n_fail_decomp += 1
            continue
        frag_counts.append(len(frags))

        reasm = assemble_fragments(frags)
        if reasm is None:
            n_fail_assem += 1
            continue

        reasm_mol = Chem.MolFromSmiles(reasm)
        if reasm_mol is None:
            n_fail_assem += 1
            continue
        reasm_can = Chem.MolToSmiles(reasm_mol, canonical=True)

        if orig_can == reasm_can:
            n_ok += 1
        else:
            n_fail_assem += 1

    total = len(sample) - n_fail_decomp
    exact_rate = n_ok / len(sample) if len(sample) > 0 else 0.0
    results_by_seed.append({
        'seed': seed,
        'n_sample': len(sample),
        'n_fail_decomp': n_fail_decomp,
        'n_fail_assem': n_fail_assem,
        'n_exact_match': n_ok,
        'exact_recon_rate': exact_rate,
        'mean_frags': np.mean(frag_counts) if frag_counts else 0.0,
    })
    print(f'Seed {seed}: exact_recon={exact_rate:.4f} '
          f'({n_ok}/{len(sample)}) fail_decomp={n_fail_decomp} '
          f'fail_assem={n_fail_assem} avg_frags={np.mean(frag_counts):.2f}')

rates = [r['exact_recon_rate'] for r in results_by_seed]
summary = {
    'method': 'Fiedler-BFS v2',
    'n_seeds': N_SEEDS,
    'n_mols_per_seed': N_MOLS,
    'exact_recon_mean': round(np.mean(rates), 4),
    'exact_recon_std':  round(np.std(rates), 4),
    'per_seed': results_by_seed,
}
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, 'w') as f:
    json.dump(summary, f, indent=2)

print(f'\nExact SMILES reconstruction: {summary["exact_recon_mean"]:.4f} ± {summary["exact_recon_std"]:.4f}')
print(f'Saved: {OUT_PATH}')
