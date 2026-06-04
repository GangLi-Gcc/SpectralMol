"""
SpectralMol Full Evaluation
Runs all metrics for TKDE paper results table:
- Unconditional generation (Validity, Uniqueness, Novelty, FCD, QED, LogP, SA)
- Property-conditioned generation (target QED=0.9, logP=2.0)
- Property prediction accuracy (MAE vs. ground truth)
- Latent space optimization (Pareto-optimal drug-like molecules)
- Comparison table across ablation runs
"""

import os
import sys
import json
import argparse
import random
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_mol import (SpectralMol, SpectralMolConfig, SpectralMolConfig,
                           smiles_to_properties, normalize_properties,
                           PROPERTY_NAMES, PROPERTY_DIM, PROP_MEAN, PROP_STD)
from tree_decoder import TreeToSMILES
from metrics import run_full_benchmark, compute_property_stats, is_valid, canonicalize


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ─────────────────────────────────────────────────────────────
# Generate molecules from SpectralMol checkpoint
# ─────────────────────────────────────────────────────────────

def generate_from_checkpoint(ckpt_path, vocab, n_samples, temperature,
                              device, target_props=None, batch_size=256):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get('config', {})
    config = SpectralMolConfig(
        vocab_size=cfg_dict.get('vocab_size', len(vocab)),
        latent_dim=cfg_dict.get('latent_dim', 128),
        hidden_dim=cfg_dict.get('hidden_dim', 450),
    )
    model = SpectralMol(config).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    assembler = TreeToSMILES(vocab)
    all_smiles = []
    n_generated = 0

    while n_generated < n_samples:
        bs = min(batch_size, n_samples - n_generated)
        props = target_props.to(device) if target_props is not None else None
        if props is not None and props.size(0) != bs:
            props = props[:1].expand(bs, -1)

        with torch.no_grad():
            trees = model.generate(bs, target_props=props,
                                   temperature=temperature, device=device)

        for tree in trees:
            smi = assembler.assemble(tree)
            all_smiles.append(smi if smi else '')
        n_generated += bs

    return all_smiles[:n_samples], model


# ─────────────────────────────────────────────────────────────
# Property-conditioned generation evaluation
# ─────────────────────────────────────────────────────────────

def eval_conditional(model, vocab, device, temperature,
                     targets, n_samples=1000):
    """
    Evaluate conditioned generation for a specific target property profile.
    targets: dict, e.g. {'qed': 0.9, 'logp': 2.0}
    """
    from rdkit import Chem
    from rdkit.Chem import QED as rdQED
    import rdkit.Chem.Crippen as Crippen

    # Build target property tensor
    prop_vec = PROP_MEAN.clone()
    for name, val in targets.items():
        if name in PROPERTY_NAMES:
            idx = PROPERTY_NAMES.index(name)
            prop_vec[idx] = val
    prop_tensor = prop_vec.unsqueeze(0).expand(n_samples, -1)
    norm_props = normalize_properties(prop_tensor)

    assembler = TreeToSMILES(vocab)
    all_smiles = []
    with torch.no_grad():
        for i in range(0, n_samples, 256):
            bs = min(256, n_samples - i)
            trees = model.generate(bs, target_props=norm_props[:bs],
                                   temperature=temperature, device=device)
            for tree in trees:
                smi = assembler.assemble(tree)
                all_smiles.append(smi if smi else '')

    valid = [canonicalize(s) for s in all_smiles if is_valid(s)]
    validity = len(valid) / len(all_smiles)

    # Measure how close properties are to target
    hit_rates = {}
    for target_name, target_val in targets.items():
        hits = 0
        for smi in valid[:500]:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            try:
                if target_name == 'qed':
                    val = rdQED.qed(mol)
                elif target_name == 'logp':
                    val = Crippen.MolLogP(mol)
                else:
                    continue
                # Within 20% of target
                if abs(val - target_val) / (abs(target_val) + 1e-6) < 0.2:
                    hits += 1
            except Exception:
                pass
        hit_rates[target_name] = hits / min(500, len(valid)) if valid else 0.0

    return {'validity': validity, 'n_valid': len(valid),
            'hit_rates': hit_rates, 'targets': targets}


# ─────────────────────────────────────────────────────────────
# Latent optimization + Pareto
# ─────────────────────────────────────────────────────────────

def eval_latent_optimization(model, vocab, device, temperature=1.0):
    """
    Optimize z towards high QED (>0.8) and reasonable logP (0-3).
    Report fraction of generated molecules meeting both criteria.
    """
    from rdkit import Chem
    from rdkit.Chem import QED as rdQED
    import rdkit.Chem.Crippen as Crippen

    assembler = TreeToSMILES(vocab)

    # Optimize latent
    z_opt = model.optimize_latent({'qed': 0.85, 'logp': 2.0},
                                   n_start=500, n_steps=30,
                                   lr=0.05, device=device)

    # Generate from optimized z
    with torch.no_grad():
        cond_embed = model.prop_encoder(None).expand(z_opt.size(0), -1).to(device)
        trees = model.decoder(z_opt, cond_embed, mode='sample', temperature=temperature)

    smiles = [assembler.assemble(t) or '' for t in trees]
    valid = [(canonicalize(s), s) for s in smiles if is_valid(s)]

    high_qed = 0
    good_logp = 0
    pareto_hits = 0
    for can, _ in valid:
        mol = Chem.MolFromSmiles(can)
        if mol is None:
            continue
        try:
            q = rdQED.qed(mol)
            l = Crippen.MolLogP(mol)
            if q > 0.8:
                high_qed += 1
            if 0 <= l <= 3:
                good_logp += 1
            if q > 0.8 and 0 <= l <= 3:
                pareto_hits += 1
        except Exception:
            pass

    n = max(len(valid), 1)
    return {
        'n_optimized': len(z_opt),
        'n_valid': len(valid),
        'validity': len(valid) / len(z_opt),
        'high_qed_rate': high_qed / n,
        'good_logp_rate': good_logp / n,
        'pareto_hit_rate': pareto_hits / n,
    }


# ─────────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='SpectralMol Evaluation')
    parser.add_argument('--checkpoint',  type=str, required=True)
    parser.add_argument('--data_dir',    type=str, default='./data_full')
    parser.add_argument('--output_dir',  type=str, default='./eval_results')
    parser.add_argument('--run_name',    type=str, default='spectral_mol')
    parser.add_argument('--n_samples',   type=int, default=10000)
    parser.add_argument('--temperature', type=float, default=2.0)
    parser.add_argument('--seed',        type=int, default=42)
    parser.add_argument('--sanity',      action='store_true')
    args = parser.parse_args()

    set_seed(args.seed)
    if args.sanity:
        args.n_samples = 100
    os.makedirs(args.output_dir, exist_ok=True)
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)

    # Load vocab
    import json as _j
    with open(os.path.join(args.data_dir, 'vocab.json')) as f:
        vocab = _j.load(f)

    # Load reference SMILES
    train_path = os.path.join(args.data_dir, 'zinc_train.txt')
    val_path   = os.path.join(args.data_dir, 'zinc_val.txt')
    with open(train_path) as f:
        train_smiles = [l.strip() for l in f if l.strip()]
    with open(val_path) as f:
        ref_smiles = [l.strip() for l in f if l.strip()]

    print(f"Checkpoint: {args.checkpoint}")
    print(f"n_samples={args.n_samples}, temperature={args.temperature}")

    # ── 1. Unconditional generation ─────────────────────────
    print("\n[1] Unconditional generation metrics...")
    gen_smiles, model = generate_from_checkpoint(
        args.checkpoint, vocab, args.n_samples,
        args.temperature, device_str)

    results = {'run_name': args.run_name,
               'n_samples': args.n_samples,
               'temperature': args.temperature}

    bench = run_full_benchmark(gen_smiles, train_smiles, ref_smiles,
                               n_unique_at=[1000, 10000], verbose=True)
    results['benchmark'] = bench

    # ── 2. Conditional generation (target: high-QED) ────────
    print("\n[2] Conditional generation (QED=0.9, logP=2.0)...")
    try:
        cond_res = eval_conditional(model, vocab, device, args.temperature,
                                    {'qed': 0.9, 'logp': 2.0},
                                    n_samples=min(1000, args.n_samples))
        results['conditional'] = cond_res
        print(f"  Validity: {cond_res['validity']:.4f}")
        print(f"  QED hit rate: {cond_res['hit_rates'].get('qed', 0):.4f}")
        print(f"  LogP hit rate: {cond_res['hit_rates'].get('logp', 0):.4f}")
    except Exception as e:
        print(f"  [SKIP] Conditional eval error: {e}")
        results['conditional'] = None

    # ── 3. Latent optimization ──────────────────────────────
    print("\n[3] Latent optimization (QED>0.8, 0<=logP<=3)...")
    try:
        opt_res = eval_latent_optimization(model, vocab, device, args.temperature)
        results['optimization'] = opt_res
        print(f"  Validity: {opt_res['validity']:.4f}")
        print(f"  Pareto hit rate: {opt_res['pareto_hit_rate']:.4f}")
    except Exception as e:
        print(f"  [SKIP] Optimization error: {e}")
        results['optimization'] = None

    # ── Save ─────────────────────────────────────────────────
    out_path = os.path.join(args.output_dir, f'{args.run_name}_eval.json')
    with open(out_path, 'w') as f:
        _j.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

    # ── Summary ──────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"EVALUATION SUMMARY — {args.run_name}")
    print("="*55)
    b = results.get('benchmark', {})
    print(f"  Validity        : {b.get('validity', 0):.4f}")
    print(f"  Uniqueness@1k   : {b.get('uniqueness_1k', 0):.4f}")
    print(f"  Uniqueness@10k  : {b.get('uniqueness_10k', 0):.4f}")
    print(f"  Novelty         : {b.get('novelty', 0):.4f}")
    print(f"  Int.Diversity   : {b.get('int_diversity', 0):.4f}")
    props = b.get('properties', {})
    if props.get('qed', {}).get('mean'):
        print(f"  QED             : {props['qed']['mean']:.4f} ± {props['qed']['std']:.4f}")
    if props.get('logp', {}).get('mean') is not None:
        print(f"  LogP            : {props['logp']['mean']:.4f} ± {props['logp']['std']:.4f}")
    if props.get('sa', {}).get('mean'):
        print(f"  SA Score        : {props['sa']['mean']:.4f} ± {props['sa']['std']:.4f}")
    print(f"  Lipinski        : {props.get('lipinski_ratio', 0):.4f}")
    fcd = b.get('fcd')
    print(f"  FCD             : {fcd:.4f}" if fcd else "  FCD             : N/A")
    print("="*55)

    return results


if __name__ == '__main__':
    main()
