"""
eval_before_baseline.py  — Issue 5
=====================================
Compute "before optimization" baseline for latent optimization table:
sample 500 random z from N(0,I), decode WITHOUT gradient steps,
measure high-QED / good-LogP / Pareto rates.
"""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spectral_mol import SpectralMol, SpectralMolConfig
from tree_decoder import TreeToSMILES
from metrics import is_valid, canonicalize
from rdkit import Chem
from rdkit.Chem import QED as rdQED
import rdkit.Chem.Crippen as Crippen

BASE     = os.path.expanduser('~/experiments/fbst_vae')
CKPT     = os.path.join(BASE, 'experiments_v2/E1_v2_full/best_model.pt')
DATA_DIR = os.path.join(BASE, 'data_full_v2')
OUT_PATH = os.path.join(BASE, 'eval_results_v2/before_baseline.json')
N        = 500
DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

import json as _j
with open(os.path.join(DATA_DIR, 'vocab.json')) as f:
    vocab = _j.load(f)

ckpt   = torch.load(CKPT, map_location=DEVICE, weights_only=False)
cfg    = ckpt.get('config', {})
config = SpectralMolConfig(
    vocab_size=cfg.get('vocab_size', len(vocab)),
    latent_dim=cfg.get('latent_dim', 128),
    hidden_dim=cfg.get('hidden_dim', 450),
)
model = SpectralMol(config).to(DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
assembler = TreeToSMILES(vocab)
print(f'Model loaded. Device: {DEVICE}')

# Sample random z and decode WITHOUT optimization
torch.manual_seed(42)
z = torch.randn(N, cfg.get('latent_dim', 128)).to(DEVICE)

smiles_list = []
with torch.no_grad():
    trees = model.generate(N, target_props=None, temperature=1.0, device=DEVICE)
    for tree in trees:
        smi = assembler.assemble(tree)
        smiles_list.append(smi if smi else '')

valid = [canonicalize(s) for s in smiles_list if is_valid(s)]
print(f'Valid: {len(valid)}/{N}')

high_qed = good_logp = pareto = 0
for s in valid:
    mol = Chem.MolFromSmiles(s)
    if mol is None: continue
    try:
        q = rdQED.qed(mol)
        l = Crippen.MolLogP(mol)
        if q > 0.8:   high_qed += 1
        if 0 <= l <= 3: good_logp += 1
        if q > 0.8 and 0 <= l <= 3: pareto += 1
    except: pass

n = max(len(valid), 1)
results = {
    'n_samples': N,
    'n_valid': len(valid),
    'high_qed_rate_before':  round(high_qed / n, 4),
    'good_logp_rate_before': round(good_logp / n, 4),
    'pareto_rate_before':    round(pareto / n, 4),
    'note': 'Before = random z from N(0,I) decoded without gradient optimization'
}
with open(OUT_PATH, 'w') as f:
    _j.dump(results, f, indent=2)

print(f'High-QED (>0.8):        {results["high_qed_rate_before"]:.4f}')
print(f'Good-LogP (0-3):        {results["good_logp_rate_before"]:.4f}')
print(f'Pareto (both):          {results["pareto_rate_before"]:.4f}')
print(f'Saved: {OUT_PATH}')
