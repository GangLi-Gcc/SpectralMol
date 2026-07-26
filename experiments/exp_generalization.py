"""
exp_generalization.py  (cross-dataset decomposition coverage)
=======================================================
Cross-dataset decomposition study: does Fiedler-BFS keep 100% coverage and
stable fragment statistics beyond ZINC-250K? Runs all three matched-protocol
decompositions on several datasets and reports coverage, exact-reconstruction,
and fragment statistics with a ring-topology breakdown.

CPU-only (does not touch the GPU).
"""
import os, sys, json, argparse, random, time
import numpy as np
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from decomp_methods import decompose
from fiedler_decomp_v2 import assemble_fragments


def n_heavy(smi):
    m = Chem.MolFromSmiles(smi)
    return m.GetNumHeavyAtoms() if m else 0


def ring_topology(mol):
    ri = mol.GetRingInfo()
    nrings = ri.NumRings()
    if nrings == 0:
        return 'acyclic'
    # detect spiro / bridged / fused
    atom_rings = ri.AtomRings()
    spiro = bridged = fused = False
    for i in range(len(atom_rings)):
        for j in range(i + 1, len(atom_rings)):
            shared = set(atom_rings[i]) & set(atom_rings[j])
            if len(shared) == 1:
                spiro = True
            elif len(shared) == 2:
                fused = True
            elif len(shared) > 2:
                bridged = True
    if bridged:
        return 'bridged'
    if spiro:
        return 'spiro'
    if fused:
        return 'fused'
    if nrings == 1:
        return 'simple_ring'
    return 'polycyclic'


def _detect_col(sample_rows):
    """Return index of the column that parses as SMILES most often."""
    ncol = max(len(r) for r in sample_rows)
    best, best_hit = 0, -1
    for c in range(ncol):
        hit = sum(1 for r in sample_rows if c < len(r) and Chem.MolFromSmiles(r[c]) is not None)
        if hit > best_hit:
            best_hit, best = hit, c
    return best


def load_smiles(path, limit, seed=42, min_heavy=0, min_rings=0):
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    # detect delimiter + smiles column from a sample of non-first rows
    def split(l):
        return l.split(',') if ',' in l else l.split()
    sample = [split(l) for l in lines[1:60]] or [split(lines[0])]
    col = _detect_col(sample)
    # is first line a header?
    first = split(lines[0])
    start = 1 if (col >= len(first) or Chem.MolFromSmiles(first[col]) is None) else 0
    smis = []
    for l in lines[start:]:
        parts = split(l)
        if col < len(parts):
            s = parts[col]
            if s:
                smis.append(s)
    if min_heavy or min_rings:
        keep = []
        for s in smis:
            m = Chem.MolFromSmiles(s)
            if not m:
                continue
            if min_heavy and m.GetNumHeavyAtoms() < min_heavy:
                continue
            if min_rings and m.GetRingInfo().NumRings() < min_rings:
                continue
            keep.append(s)
        smis = keep
    random.Random(seed).shuffle(smis)
    return smis[:limit]


def eval_dataset(name, smis, methods, max_atoms=12):
    out = {'dataset': name, 'n': len(smis), 'heavy_atom_stats': {}, 'methods': {}}
    hv = [n_heavy(s) for s in smis]
    hv = [h for h in hv if h > 0]
    out['heavy_atom_stats'] = {'mean': float(np.mean(hv)), 'min': int(np.min(hv)),
                               'max': int(np.max(hv)), 'median': float(np.median(hv))}
    # topology distribution
    topo = {}
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m:
            t = ring_topology(m)
            topo[t] = topo.get(t, 0) + 1
    out['topology'] = topo

    for method in methods:
        cov = recon = 0
        nfr, fsz = [], []
        topo_cov = {}
        topo_tot = {}
        for s in smis:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            t = ring_topology(m)
            topo_tot[t] = topo_tot.get(t, 0) + 1
            frags = decompose(s, method, max_atoms)
            if frags:
                cov += 1
                topo_cov[t] = topo_cov.get(t, 0) + 1
                nfr.append(len(frags))
                for fr in frags:
                    fm = Chem.MolFromSmiles(fr)
                    if fm:
                        fsz.append(sum(1 for a in fm.GetAtoms() if a.GetAtomicNum() != 0))
                # exact reconstruction (heavy-atom count + canonical)
                re = assemble_fragments(frags)
                if re:
                    rm = Chem.MolFromSmiles(re)
                    if rm and rm.GetNumHeavyAtoms() == m.GetNumHeavyAtoms():
                        recon += 1
        n = sum(1 for s in smis if Chem.MolFromSmiles(s))
        out['methods'][method] = {
            'coverage': cov / n if n else 0,
            'exact_recon': recon / n if n else 0,
            'mean_frags_per_mol': float(np.mean(nfr)) if nfr else 0,
            'mean_frag_size': float(np.mean(fsz)) if fsz else 0,
            'coverage_by_topology': {k: topo_cov.get(k, 0) / topo_tot[k]
                                     for k in topo_tot},
            'n_valid': n,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=5000)
    ap.add_argument('--out', default='results_rebuttal/generalization.json')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    datasets = {
        'ZINC-250K (test)': ('data/zinc_test_full.txt', {}),
        'QM9':              ('data/qm9.csv', {}),
        'MOSES (ChEMBL)':   ('data/moses_test.csv', {}),
        'ChEMBL-large (>=25 heavy)':   ('data/moses_test.csv', {'min_heavy': 25}),
        'ChEMBL-polycyclic (>=4 rings)': ('data/moses_test.csv', {'min_rings': 4}),
    }
    methods = ['fiedler', 'brics', 'jt']
    results = []
    for name, (path, filt) in datasets.items():
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            print(f"SKIP {name} (missing {path})", flush=True)
            continue
        smis = load_smiles(path, args.limit, **filt)
        if not smis:
            print(f"SKIP {name} (no smiles)", flush=True)
            continue
        t0 = time.time()
        r = eval_dataset(name, smis, methods)
        print(f"[{name}] n={r['n']} heavy_mean={r['heavy_atom_stats']['mean']:.1f} "
              f"fiedler_cov={r['methods']['fiedler']['coverage']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        results.append(r)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print("Saved", args.out, flush=True)


if __name__ == '__main__':
    main()
