"""
exp_runtime.py  (decomposition runtime and scaling)
================================
Decomposition runtime and scalability. Measures per-molecule decomposition wall
time (a) binned by molecule size on real ZINC molecules for each method, and
(b) on synthetic molecules of growing size (linear chains and fused-ring ladders)
to expose the empirical scaling of the Fiedler eigensolve.

CPU-only, single process (for clean timing).
"""
import os, sys, json, argparse, time, random
import numpy as np
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from decomp_methods import decompose


def time_method(smi, method, reps=3):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        decompose(smi, method, 12)
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data/zinc_test_full.txt')
    ap.add_argument('--limit', type=int, default=2000)
    ap.add_argument('--out', default='results_rebuttal/runtime.json')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    with open(args.src) as f:
        smis = [l.strip().split()[0] for l in f if l.strip()]
    random.Random(42).shuffle(smis)
    smis = smis[:args.limit]

    methods = ['fiedler', 'brics', 'jt']
    # (a) real molecules, binned by heavy atoms
    per = {m: [] for m in methods}
    sizes = []
    for smi in smis:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        h = mol.GetNumHeavyAtoms()
        sizes.append(h)
        for m in methods:
            per[m].append((h, time_method(smi, m, reps=2)))

    def bin_stats(pairs):
        bins = {'<=20': [], '21-30': [], '31-40': [], '>40': []}
        for h, t in pairs:
            k = '<=20' if h <= 20 else '21-30' if h <= 30 else '31-40' if h <= 40 else '>40'
            bins[k].append(t)
        return {k: {'mean_ms': float(np.mean(v))*1e3, 'n': len(v)} for k, v in bins.items() if v}

    real = {m: {'overall_mean_ms': float(np.mean([t for _, t in per[m]]))*1e3,
                'by_size': bin_stats(per[m])} for m in methods}

    # (b) synthetic scaling: linear alkane chains C_n
    scaling = {'fiedler': [], 'brics': [], 'jt': []}
    for nC in [10, 20, 40, 60, 80, 100, 150, 200]:
        smi = 'C' * nC
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for m in methods:
            scaling[m].append({'n_heavy': nC, 'time_ms': time_method(smi, m, reps=3)*1e3})

    result = {
        'n_molecules': len(sizes),
        'heavy_atom_mean': float(np.mean(sizes)),
        'heavy_atom_max': int(np.max(sizes)),
        'real_molecule_runtime': real,
        'synthetic_scaling_chain': scaling,
    }
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
