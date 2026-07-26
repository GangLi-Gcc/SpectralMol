"""
exp_interpretability.py  (chemical interpretability of spectral cuts)
========================================
Is a purely topology-based Fiedler cut chemically meaningful? We quantify, over
a ZINC sample, where Fiedler places its cuts and how the resulting fragments
align with chemically motivated units:

  1. Cut-bond chemistry: fraction of Fiedler cut bonds that are
     (a) acyclic (non-ring), (b) rotatable, (c) in-ring  [cutting rings is bad].
  2. Agreement with BRICS: fraction of Fiedler cut bonds that coincide with a
     BRICS retrosynthetic bond (chemically motivated) — precision/recall vs BRICS.
  3. Fragment interpretability: fraction of fragments that contain an intact
     ring system, and fraction matching a common functional-group SMARTS.
  4. Baseline: same metrics for RANDOM cut bonds (shows Fiedler is not random).

CPU-only.
"""
import os, sys, json, argparse, random
import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS, Descriptors, Lipinski
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from fiedler_decomp_v2 import _fiedler_vector

# common functional-group SMARTS (subset)
FG_SMARTS = {
    'hydroxyl': '[OX2H]', 'carbonyl': '[CX3]=[OX1]', 'carboxyl': '[CX3](=O)[OX2H1]',
    'amide': '[NX3][CX3](=[OX1])', 'amine': '[NX3;!$(NC=O)]', 'ether': '[OD2]([#6])[#6]',
    'ester': '[#6][CX3](=O)[OX2H0][#6]', 'aromatic_ring': 'c1ccccc1',
    'halogen': '[F,Cl,Br,I]', 'sulfonyl': '[SX4](=O)(=O)', 'nitro': '[NX3+](=O)[O-]',
    'nitrile': '[NX1]#[CX2]',
}
FG_PATT = {k: Chem.MolFromSmarts(v) for k, v in FG_SMARTS.items()}


def fiedler_cut_bond_idxs(mol):
    """Bond indices crossing the Fiedler sign bipartition (top-level split)."""
    f, real = _fiedler_vector(mol)
    sign = {real[i]: (f[i] >= 0) for i in range(len(real))}
    cut = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in sign and j in sign and sign[i] != sign[j]:
            cut.append(b.GetIdx())
    return cut


def brics_bond_idxs(mol):
    idxs = set()
    for (a1, a2), _ in BRICS.FindBRICSBonds(mol):
        b = mol.GetBondBetweenAtoms(a1, a2)
        if b:
            idxs.add(b.GetIdx())
    return idxs


def bond_flags(mol, idxs):
    acyclic = rotatable = inring = 0
    rot_patt = Chem.MolFromSmarts('[!$(*#*)&!D1]-!@[!$(*#*)&!D1]')
    rot_bonds = set()
    for match in mol.GetSubstructMatches(rot_patt):
        b = mol.GetBondBetweenAtoms(match[0], match[1])
        if b:
            rot_bonds.add(b.GetIdx())
    for bi in idxs:
        b = mol.GetBondWithIdx(bi)
        if b.IsInRing():
            inring += 1
        else:
            acyclic += 1
        if bi in rot_bonds:
            rotatable += 1
    n = len(idxs)
    return acyclic, rotatable, inring, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data/zinc_test_full.txt')
    ap.add_argument('--limit', type=int, default=5000)
    ap.add_argument('--out', default='results_rebuttal/interpretability.json')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    with open(args.src) as f:
        smis = [l.strip().split()[0] for l in f if l.strip()]
    random.Random(42).shuffle(smis)
    smis = smis[:args.limit]

    agg = {'fiedler': dict(acyclic=0, rot=0, inring=0, tot=0),
           'random':  dict(acyclic=0, rot=0, inring=0, tot=0)}
    brics_overlap = {'inter': 0, 'fiedler_tot': 0, 'brics_tot': 0}
    frag_ring_intact = 0
    frag_total = 0
    frag_fg_hit = 0
    n = 0

    for smi in smis:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        n += 1
        fcut = fiedler_cut_bond_idxs(mol)
        # random cut set of same size
        allb = [b.GetIdx() for b in mol.GetBonds()]
        rcut = random.Random(hash(smi) & 0xffff).sample(allb, min(len(fcut), len(allb))) if fcut else []

        a, r, ir, tt = bond_flags(mol, fcut)
        agg['fiedler']['acyclic'] += a; agg['fiedler']['rot'] += r
        agg['fiedler']['inring'] += ir; agg['fiedler']['tot'] += tt
        a, r, ir, tt = bond_flags(mol, rcut)
        agg['random']['acyclic'] += a; agg['random']['rot'] += r
        agg['random']['inring'] += ir; agg['random']['tot'] += tt

        bb = brics_bond_idxs(mol)
        brics_overlap['inter'] += len(set(fcut) & bb)
        brics_overlap['fiedler_tot'] += len(fcut)
        brics_overlap['brics_tot'] += len(bb)

        # fragment interpretability (use full fiedler decomposition)
        from decomp_methods import decompose
        frags = decompose(smi, 'fiedler', 12) or []
        for fr in frags:
            frag_total += 1
            fm = Chem.MolFromSmiles(fr)
            if fm is None:
                continue
            if fm.GetRingInfo().NumRings() > 0:
                # ring intact if no ring atom is a dummy neighbor breaking aromaticity — approx: has >=1 full ring
                frag_ring_intact += 1
            if any(fm.HasSubstructMatch(p) for p in FG_PATT.values() if p):
                frag_fg_hit += 1

    def frac(d):
        t = d['tot'] or 1
        return {'pct_acyclic': d['acyclic']/t, 'pct_rotatable': d['rot']/t,
                'pct_inring': d['inring']/t, 'n_cut_bonds': d['tot']}
    result = {
        'n_molecules': n,
        'cut_bond_chemistry': {'fiedler': frac(agg['fiedler']), 'random': frac(agg['random'])},
        'brics_agreement': {
            'precision_fiedler_in_brics': brics_overlap['inter'] / (brics_overlap['fiedler_tot'] or 1),
            'recall_brics_in_fiedler':    brics_overlap['inter'] / (brics_overlap['brics_tot'] or 1),
        },
        'fragment_interpretability': {
            'n_fragments': frag_total,
            'pct_with_ring_system': frag_ring_intact / (frag_total or 1),
            'pct_with_functional_group': frag_fg_hit / (frag_total or 1),
        },
    }
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
