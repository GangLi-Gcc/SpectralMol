#!/usr/bin/env python3
"""
compute_real_fcd.py
====================
Generate SMILES from trained E1 checkpoint and compute real FCD.
Runs on GPU server. Outputs fcd_real_results.json.
"""
import os, sys, json, random
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spectral_mol import SpectralMol, SpectralMolConfig
from tree_decoder import TreeToSMILES
from metrics import (compute_validity, compute_uniqueness, compute_novelty,
                     compute_property_stats, compute_fcd, canonicalize, is_valid)

# ── Config ────────────────────────────────────────────────────
BASE       = os.path.expanduser('~/experiments/fbst_vae')
CKPT       = os.path.join(BASE, 'experiments/E1_spectral_mol_full/best_model.pt')
DATA_DIR   = os.path.join(BASE, 'data_full')
OUT_PATH   = os.path.join(BASE, 'eval_results/fcd_real_results.json')
N_SAMPLES  = 10000
BATCH_SIZE = 512
SEED       = 42

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── Load vocab ────────────────────────────────────────────────
with open(os.path.join(DATA_DIR, 'vocab.json')) as f:
    vocab = json.load(f)
print(f"Vocab size: {len(vocab)}")

# ── Load reference SMILES (zinc_val.txt) ─────────────────────
with open(os.path.join(DATA_DIR, 'zinc_val.txt')) as f:
    ref_smiles = [l.strip() for l in f if l.strip()]
with open(os.path.join(DATA_DIR, 'zinc_train.txt')) as f:
    train_smiles = [l.strip() for l in f if l.strip()]
print(f"Reference: {len(ref_smiles)}, Train: {len(train_smiles)}")

# ── Load model ────────────────────────────────────────────────
ckpt = torch.load(CKPT, map_location=device, weights_only=False)
cfg  = ckpt.get('config', {})
config = SpectralMolConfig(
    vocab_size=cfg.get('vocab_size', len(vocab)),
    latent_dim=cfg.get('latent_dim', 128),
    hidden_dim=cfg.get('hidden_dim', 450),
)
model = SpectralMol(config).to(device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"Model loaded from epoch {ckpt.get('epoch', '?')}, val_loss={ckpt.get('best_val_loss', '?'):.4f}")

assembler = TreeToSMILES(vocab)

def generate(temperature, n=N_SAMPLES):
    smiles = []
    with torch.no_grad():
        for i in range(0, n, BATCH_SIZE):
            bs = min(BATCH_SIZE, n - i)
            trees = model.generate(bs, target_props=None,
                                   temperature=temperature, device=device)
            for tree in trees:
                smi = assembler.assemble(tree)
                smiles.append(smi if smi else '')
            if (i // BATCH_SIZE) % 5 == 0:
                print(f"  Generated {min(i+bs, n)}/{n}", end='\r')
    print()
    return smiles

results = {}

for tau in [1.0, 2.0]:
    print(f"\n{'='*50}")
    print(f"Generating {N_SAMPLES} molecules at tau={tau} ...")
    gen = generate(tau)

    # Save SMILES
    smiles_path = os.path.join(BASE, f'eval_results/generated_tau{tau}.txt')
    with open(smiles_path, 'w') as f:
        f.write('\n'.join(gen))
    print(f"Saved: {smiles_path}")

    # Metrics
    val_res  = compute_validity(gen)
    valid    = val_res['valid_canonical']
    uniq_1k  = compute_uniqueness(valid, 1000)
    uniq_10k = compute_uniqueness(valid, 10000)
    novelty  = compute_novelty(valid, set(train_smiles))
    props    = compute_property_stats(valid[:5000])
    fcd_score = compute_fcd(gen, ref_smiles)

    print(f"  Validity:   {val_res['validity']:.4f}")
    print(f"  Uniq@1k:    {uniq_1k:.4f}")
    print(f"  Uniq@10k:   {uniq_10k:.4f}")
    print(f"  Novelty:    {novelty:.4f}")
    print(f"  QED:        {props['qed']['mean']:.4f}")
    print(f"  LogP:       {props['logp']['mean']:.4f}")
    print(f"  SA:         {props['sa']['mean']:.4f}")
    print(f"  FCD:        {fcd_score}")

    results[f'tau_{tau}'] = {
        'temperature': tau,
        'n_samples': N_SAMPLES,
        'validity':   val_res['validity'],
        'uniqueness_1k':  uniq_1k,
        'uniqueness_10k': uniq_10k,
        'novelty':    novelty,
        'qed_mean':   props['qed']['mean'],
        'qed_std':    props['qed']['std'],
        'logp_mean':  props['logp']['mean'],
        'logp_median':props['logp']['median'],
        'sa_mean':    props['sa']['mean'],
        'mw_median':  props['mw']['median'],
        'lipinski':   props['lipinski_ratio'],
        'fcd':        fcd_score,
        'smiles_path': smiles_path,
    }

with open(OUT_PATH, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nAll results saved to {OUT_PATH}")
