"""
exp_conditional_q4.py  (property-conditioning diagnostics)
=======================================================
Robust conditioning metrics on the trained property-conditioned model.
For each of FIVE single-property targets, generate n molecules conditioned on the
target and compare against the UNCONDITIONED model (null embedding), reporting:
  - hit rate (within +/-20% of target)
  - MAE (mean |generated - target|)
  - mean shift (conditioned mean - unconditioned mean) toward target
  - KS statistic between conditioned and unconditioned property distributions
This gives the robust metrics R3-Q4 asks for and lets us honestly state whether
conditioning shifts the distribution toward targets.

Usage: python exp_conditional_q4.py --checkpoint q2_exp/Q2_fiedler/best_model.pt --data_dir data_fiedler
"""
import os, sys, json, argparse, random
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from spectral_mol import (SpectralMol, SpectralMolConfig, normalize_properties,
                          PROPERTY_NAMES, PROP_MEAN)
from tree_decoder import TreeToSMILES
from metrics import canonicalize, is_valid
from rdkit import Chem
from rdkit.Chem import QED as rdQED, Descriptors
import rdkit.Chem.Crippen as Crippen
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

PROP_FN = {
    'qed': lambda m: rdQED.qed(m),
    'logp': lambda m: Crippen.MolLogP(m),
    'sa': None,  # filled if sascorer available
    'mw': lambda m: Descriptors.ExactMolWt(m),
    'tpsa': lambda m: rdmd.CalcTPSA(m),
}


def load_model(ckpt_path, vocab, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    c = ckpt.get('config', {})
    cfg = SpectralMolConfig(vocab_size=c.get('vocab_size', len(vocab)),
                            latent_dim=c.get('latent_dim', 128),
                            hidden_dim=c.get('hidden_dim', 450))
    m = SpectralMol(cfg).to(device)
    m.load_state_dict(ckpt['model_state_dict'])
    m.eval()
    return m


def generate(model, vocab, device, tau, n, target=None):
    asm = TreeToSMILES(vocab)
    props = None
    if target is not None:
        pv = PROP_MEAN.clone()
        for k, v in target.items():
            if k in PROPERTY_NAMES:
                pv[PROPERTY_NAMES.index(k)] = v
        props = normalize_properties(pv.unsqueeze(0).expand(n, -1)).to(device)
    out = []
    with torch.no_grad():
        for i in range(0, n, 256):
            bs = min(256, n - i)
            p = props[:bs] if props is not None else None
            trees = model.generate(bs, target_props=p, temperature=tau, device=device)
            for t in trees:
                s = asm.assemble(t)
                out.append(s if s else '')
    return out


def prop_values(smis, prop):
    fn = PROP_FN[prop]
    vals = []
    for s in smis:
        if not is_valid(s):
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            vals.append(fn(m))
        except Exception:
            pass
    return np.array(vals)


def ks_stat(a, b):
    try:
        from scipy.stats import ks_2samp
        return float(ks_2samp(a, b).statistic)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--tau', type=float, default=1.0)
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--out', default='results_rebuttal/conditional_q4.json')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(os.path.join(args.data_dir, 'vocab.json')) as f:
        vocab = json.load(f)
    model = load_model(args.checkpoint, vocab, device)

    targets = [('qed', 0.7), ('qed', 0.9), ('logp', 2.0), ('logp', 4.0), ('sa', 3.0)]
    # unconditioned baseline pool (once)
    uncond = generate(model, vocab, device, args.tau, args.n, target=None)

    results = {'checkpoint': args.checkpoint, 'tau': args.tau, 'n': args.n, 'targets': []}
    for prop, tv in targets:
        if PROP_FN[prop] is None:
            results['targets'].append({'prop': prop, 'target': tv, 'skip': 'no scorer'})
            continue
        cond = generate(model, vocab, device, args.tau, args.n, target={prop: tv})
        cv = prop_values(cond, prop)
        uv = prop_values(uncond, prop)
        def hit(vs):
            return float(np.mean(np.abs(vs - tv) / (abs(tv) + 1e-6) < 0.2)) if len(vs) else 0.0
        def mae(vs):
            return float(np.mean(np.abs(vs - tv))) if len(vs) else None
        rec = {
            'prop': prop, 'target': tv,
            'cond_hit': hit(cv), 'uncond_hit': hit(uv),
            'cond_mae': mae(cv), 'uncond_mae': mae(uv),
            'cond_mean': float(np.mean(cv)) if len(cv) else None,
            'uncond_mean': float(np.mean(uv)) if len(uv) else None,
            'shift_toward_target': (float(np.mean(cv)) - float(np.mean(uv))) if (len(cv) and len(uv)) else None,
            'ks_cond_vs_uncond': ks_stat(cv, uv),
            'n_cond_valid': int(len(cv)), 'n_uncond_valid': int(len(uv)),
        }
        results['targets'].append(rec)
        print(json.dumps(rec), flush=True)

    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print('Saved', args.out, flush=True)


if __name__ == '__main__':
    main()
