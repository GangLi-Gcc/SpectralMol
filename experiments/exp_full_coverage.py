"""
exp_full_coverage.py
====================
Regenerate the evidence the paper needs but that was missing from raw files:
  (1) Full ZINC-250K decomposition coverage, stratified by ring topology
      -> supports the 250,000-molecule / per-topology coverage table (C001).
  (2) Fragment vocabulary statistics from the full training set
      -> supports unique-fragment count, coverage, UNK rate, size/frequency
         distribution, frags-per-molecule stats (C033).

Runs Fiedler-BFS on ALL train+val+test ZINC molecules (multiprocessing, CPU).
"""
import os, sys, json, argparse, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from fiedler_decomp_v2 import decompose_molecule

MAX_ATOMS = 12


def ring_topology(mol):
    ri = mol.GetRingInfo()
    n = ri.NumRings()
    if n == 0:
        return 'acyclic'
    rings = ri.AtomRings()
    spiro = bridged = fused = False
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            sh = len(set(rings[i]) & set(rings[j]))
            if sh == 1:
                spiro = True
            elif sh == 2:
                fused = True
            elif sh > 2:
                bridged = True
    if bridged:
        return 'bridged'
    if spiro:
        return 'spiro'
    if fused:
        return 'fused'
    return 'simple_ring' if n == 1 else 'polycyclic'


def _work(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    topo = ring_topology(mol)
    frags = decompose_molecule(smi, max_atoms=MAX_ATOMS)
    ok = bool(frags)
    return (topo, ok, tuple(frags) if frags else ())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', nargs='+',
                    default=['data/zinc_train_full.txt', 'data/zinc_valid_full.txt',
                             'data/zinc_test_full.txt'])
    ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--max_vocab', type=int, default=5000)
    ap.add_argument('--min_freq', type=int, default=2)
    ap.add_argument('--out', default='results_rebuttal/full_coverage.json')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    smis = []
    for fp in args.files:
        if os.path.exists(fp):
            with open(fp) as f:
                smis += [l.strip().split()[0] for l in f if l.strip()]
    print(f"Total molecules: {len(smis)}", flush=True)

    topo_total = Counter()
    topo_ok = Counter()
    frag_counter = Counter()   # for vocab stats (train+val+test pooled)
    n_frags_per_mol = []
    n_valid = 0
    t0 = time.time()

    with Pool(args.nproc) as pool:
        for i, r in enumerate(pool.imap(_work, smis, chunksize=500)):
            if i % 50000 == 0:
                print(f"  {i}/{len(smis)}  ({time.time()-t0:.0f}s)", flush=True)
            if r is None:
                continue
            n_valid += 1
            topo, ok, frags = r
            topo_total[topo] += 1
            if ok:
                topo_ok[topo] += 1
                frag_counter.update(frags)
                n_frags_per_mol.append(len(frags))

    # coverage table
    coverage = {}
    for t in topo_total:
        coverage[t] = {'n': topo_total[t], 'success': topo_ok[t],
                       'rate': topo_ok[t] / topo_total[t]}
    total_n = sum(topo_total.values())
    total_ok = sum(topo_ok.values())

    # vocabulary stats
    SPECIAL = 4
    ranked = frag_counter.most_common()
    kept = [(f, c) for f, c in ranked if c >= args.min_freq][: args.max_vocab - SPECIAL]
    vocab_frags = set(f for f, _ in kept)
    total_occ = sum(frag_counter.values())
    in_vocab_occ = sum(c for f, c in frag_counter.items() if f in vocab_frags)
    # fragment heavy-atom sizes for kept vocab
    sizes = []
    for f, _ in kept:
        m = Chem.MolFromSmiles(f)
        if m:
            sizes.append(sum(1 for a in m.GetAtoms() if a.GetAtomicNum() != 0))
    cum = np.cumsum([c for _, c in ranked]) / total_occ if total_occ else np.array([])

    def cum_at(k):
        return float(cum[k - 1]) if len(cum) >= k else float(cum[-1]) if len(cum) else 0.0

    vocab_stats = {
        'total_unique_fragments': len(frag_counter),
        'vocab_size_after_trunc': len(kept) + SPECIAL,
        'coverage_in_vocab': in_vocab_occ / total_occ if total_occ else 0,
        'unk_rate': 1 - (in_vocab_occ / total_occ) if total_occ else 0,
        'frag_size_mean': float(np.mean(sizes)) if sizes else 0,
        'frag_size_median': float(np.median(sizes)) if sizes else 0,
        'frag_size_min': int(np.min(sizes)) if sizes else 0,
        'frag_size_max': int(np.max(sizes)) if sizes else 0,
        'top1_freq': ranked[0][1] / total_occ if ranked else 0,
        'top10_cum': cum_at(10), 'top100_cum': cum_at(100), 'top1000_cum': cum_at(1000),
        'frags_per_mol_mean': float(np.mean(n_frags_per_mol)) if n_frags_per_mol else 0,
        'frags_per_mol_median': float(np.median(n_frags_per_mol)) if n_frags_per_mol else 0,
        'frags_per_mol_max': int(np.max(n_frags_per_mol)) if n_frags_per_mol else 0,
    }

    result = {
        'n_input': len(smis), 'n_valid': n_valid,
        'total_coverage': total_ok / total_n if total_n else 0,
        'total_molecules': total_n, 'total_success': total_ok,
        'coverage_by_topology': coverage,
        'vocab_stats': vocab_stats,
        'elapsed_s': time.time() - t0,
    }
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({'total_coverage': result['total_coverage'],
                      'by_topo': {k: v['rate'] for k, v in coverage.items()},
                      'vocab': vocab_stats}, indent=2), flush=True)
    print("Saved", args.out, flush=True)


if __name__ == '__main__':
    main()
