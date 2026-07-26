"""
exp_kernel_param.py
===================
Regenerate two pieces of missing evidence:
  (1) Kernel value analysis (C022): for 5000 random z-pairs from N(0, I_128),
      report ||z_i - z_j||^2 stats, RBF kernel values, and IMQ kernel values.
  (2) Model parameter count (C031): instantiate SpectralMol at d_z=128 and
      d_z=56 and report exact trainable-parameter counts.
"""
import os, sys, json, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))


def kernel_analysis(d=128, n=5000, seed=42):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, d, generator=g)
    zt = torch.randn(n, d, generator=g)
    d2 = ((z - zt) ** 2).sum(dim=1)  # squared distances between paired samples
    C = 2 * d
    rbf = torch.exp(-d2 / 2.0)          # sigma=1 RBF as stated in paper
    imq = C / (C + d2)
    return {
        'd_z': d, 'n_pairs': n, 'C': C,
        'dist2_mean': float(d2.mean()), 'dist2_std': float(d2.std()),
        'rbf_mean': float(rbf.mean()), 'rbf_max': float(rbf.max()),
        'imq_mean': float(imq.mean()), 'imq_std': float(imq.std()),
    }


def param_counts():
    out = {}
    try:
        from spectral_mol import SpectralMol, SpectralMolConfig
        for dz in (128, 56):
            cfg = SpectralMolConfig(vocab_size=5000, hidden_dim=450, latent_dim=dz,
                                    cond_dropout=0.1)
            model = SpectralMol(cfg)
            n = sum(p.numel() for p in model.parameters() if p.requires_grad)
            out[f'd_z={dz}'] = n
    except Exception as e:
        out['error'] = repr(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results_rebuttal/kernel_param.json')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    res = {
        'kernel_analysis_d128': kernel_analysis(128),
        'kernel_analysis_d56': kernel_analysis(56),
        'param_counts': param_counts(),
    }
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)
    print("Saved", args.out, flush=True)


if __name__ == '__main__':
    main()
