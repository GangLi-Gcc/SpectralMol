"""
fcd_decomp_diagnostic.py  — Issue 3
=====================================
Diagnostic: decompose ZINC val molecules with Fiedler-BFS v2,
reassemble them, and compute FCD of reassembled molecules vs ZINC train.

If FCD_reassembled ≈ 0  → decomposition/assembly adds no distributional error;
                           FCD gap (14.41) comes entirely from the generative model.
If FCD_reassembled >> 0 → decomposition/assembly itself introduces distributional shift.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fiedler_decomp_v2 import decompose_molecule, assemble_fragments
from metrics import compute_fcd, canonicalize
from rdkit import Chem

BASE     = os.path.expanduser('~/experiments/fbst_vae')
DATA_DIR = os.path.join(BASE, 'data_full_v2')
OUT_PATH = os.path.join(BASE, 'eval_results_v2/fcd_decomp_diagnostic.json')

# Load val + train SMILES
with open(os.path.join(DATA_DIR, 'zinc_val.txt')) as f:
    val_smiles   = [l.strip() for l in f if l.strip()]
with open(os.path.join(DATA_DIR, 'zinc_train.txt')) as f:
    train_smiles = [l.strip() for l in f if l.strip()]

print(f'Val: {len(val_smiles)}, Train: {len(train_smiles)}')

# Decompose and reassemble ALL val molecules
reassembled, n_fail, n_multi = [], 0, 0
print('Decomposing and reassembling val molecules...')
for i, smi in enumerate(val_smiles):
    if i % 2000 == 0:
        print(f'  {i}/{len(val_smiles)} (fail={n_fail})', end='\r')
    frags = decompose_molecule(smi, max_atoms=12)
    if frags is None:
        n_fail += 1
        reassembled.append(smi)  # use original as fallback
        continue
    if len(frags) > 1:
        n_multi += 1
    reasm = assemble_fragments(frags)
    if reasm and Chem.MolFromSmiles(reasm):
        can = canonicalize(reasm)
        reassembled.append(can if can else smi)
    else:
        n_fail += 1
        reassembled.append(smi)  # fallback

print(f'\nDone. Failures: {n_fail}/{len(val_smiles)} ({100*n_fail/len(val_smiles):.2f}%)')
print(f'Multi-fragment decomposed: {n_multi}/{len(val_smiles)} ({100*n_multi/len(val_smiles):.2f}%)')

# Compute FCD: reassembled val vs train
print('Computing FCD (reassembled val vs train)...')
fcd_reassembled = compute_fcd(reassembled, train_smiles[:10000])

# Compute FCD: original val vs train (should be ≈ 0)
print('Computing FCD (original val vs train, self-consistency check)...')
fcd_original = compute_fcd(val_smiles[:len(reassembled)], train_smiles[:10000])

print(f'\nFCD (original val vs train):    {fcd_original:.4f}  ← should be ≈ 0')
print(f'FCD (reassembled val vs train): {fcd_reassembled:.4f}  ← decomp/assembly error')
print(f'FCD (v2 generated vs val):       14.41  ← from eval_results_v2')
print(f'Decomp+assembly FCD contribution: {fcd_reassembled - fcd_original:.4f}')
print(f'Generative model FCD contribution: {14.41 - fcd_reassembled:.4f}')

results = {
    'n_val':          len(val_smiles),
    'n_fail':         n_fail,
    'n_multi_frag':   n_multi,
    'fcd_original_val_vs_train':     fcd_original,
    'fcd_reassembled_val_vs_train':  fcd_reassembled,
    'fcd_generated_v2':              14.41,
    'fcd_decomp_assembly_contribution': fcd_reassembled - fcd_original,
    'fcd_generative_model_contribution': 14.41 - fcd_reassembled,
}
with open(OUT_PATH, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\nSaved: {OUT_PATH}')
