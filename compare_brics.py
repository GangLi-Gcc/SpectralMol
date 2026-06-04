"""
Fiedler-BFS vs BRICS vs Random Decomposition Comparison
Key experiment: same downstream comparison framework, all three methods.
BRICS = Break Retrosynthetically Interesting Chemical Substructures (Degen et al. 2008)
"""

import json
import random
import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS
from scipy.linalg import eigh

N_MOLECULES = 5000
MAX_FRAG_SIZE = 12
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DATA_PATHS = [
    r"F:\accris\FBST_VAE\data\zinc_train.txt",
    r"F:\accris\FBST_VAE\data\train.txt",
]
ZINC_URL = "https://raw.githubusercontent.com/wengong-jin/icml18-jtnn/master/data/zinc/train.txt"


def load_zinc(n=5000):
    for path in DATA_PATHS:
        import os
        if os.path.exists(path):
            with open(path) as f:
                smiles = [l.strip() for l in f if l.strip()]
            random.shuffle(smiles)
            return smiles[:n]
    import urllib.request, os
    os.makedirs(r"F:\accris\FBST_VAE\data", exist_ok=True)
    dest = r"F:\accris\FBST_VAE\data\zinc_train.txt"
    print("Downloading ZINC...")
    urllib.request.urlretrieve(ZINC_URL, dest)
    with open(dest) as f:
        smiles = [l.strip() for l in f if l.strip()]
    random.shuffle(smiles)
    return smiles[:n]


# ─── BRICS decomposition ────────────────────────────────────────
def brics_decompose(smi):
    """Decompose via BRICS. Returns list of fragment SMILES, or [] on failure."""
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return []
        Chem.SanitizeMol(mol)
        frags = list(BRICS.BRICSDecompose(mol))
        # Clean up dummy atoms ([3*]) from BRICS output
        clean = []
        for f in frags:
            f_clean = f.replace('[3*]', '[H]').replace('[14*]', '[H]')
            m = Chem.MolFromSmiles(f_clean)
            if m is not None:
                clean.append(Chem.MolToSmiles(m, canonical=True))
        return clean if clean else [Chem.MolToSmiles(mol, canonical=True)]
    except Exception:
        return []


# ─── Fiedler decomposition (from existing code) ─────────────────
def compute_fiedler(adj):
    n = adj.shape[0]
    if n <= 1: return np.zeros(n)
    if n == 2: return np.array([-0.5, 0.5])
    D = np.diag(adj.sum(1))
    L = D - adj
    try:
        _, vecs = eigh(L)
        return vecs[:, 1]
    except Exception:
        return np.random.randn(n)


def extract_subgraph(mol, atom_set):
    try:
        rw = Chem.RWMol(mol)
        remove = sorted([i for i in range(mol.GetNumAtoms()) if i not in atom_set], reverse=True)
        for idx in remove:
            rw.RemoveAtom(idx)
        sub = rw.GetMol()
        Chem.SanitizeMol(sub)
        return sub if sub.GetNumAtoms() > 0 else None
    except Exception:
        return None


def build_adj(mol):
    n = mol.GetNumAtoms()
    adj = np.zeros((n, n))
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adj[i, j] = adj[j, i] = 1
    return adj


def fiedler_decompose_simple(mol, max_size=MAX_FRAG_SIZE, depth=0, max_depth=10):
    if mol is None: return []
    n = mol.GetNumAtoms()
    if n <= max_size or depth >= max_depth:
        s = Chem.MolToSmiles(mol, canonical=True)
        return [s] if s else []
    adj = build_adj(mol)
    fvec = compute_fiedler(adj)
    pos = [i for i in range(n) if fvec[i] >= 0]
    neg = [i for i in range(n) if fvec[i] < 0]
    if not pos or not neg:
        s = Chem.MolToSmiles(mol, canonical=True)
        return [s] if s else []
    frags = []
    for part in [pos, neg]:
        sub = extract_subgraph(mol, part)
        if sub:
            frags.extend(fiedler_decompose_simple(sub, max_size, depth+1, max_depth))
    return frags if frags else [Chem.MolToSmiles(mol, canonical=True)]


def fiedler_decompose(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None: return []
        Chem.SanitizeMol(mol)
        return fiedler_decompose_simple(mol)
    except Exception:
        return []


# ─── Random decomposition ───────────────────────────────────────
def random_decompose(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None: return []
        Chem.SanitizeMol(mol)
        n = mol.GetNumAtoms()
        if n <= MAX_FRAG_SIZE:
            s = Chem.MolToSmiles(mol, canonical=True)
            return [s] if s else []
        idx = list(range(n))
        random.shuffle(idx)
        mid = n // 2
        pos, neg = sorted(idx[:mid]), sorted(idx[mid:])
        frags = []
        for part in [pos, neg]:
            sub = extract_subgraph(mol, part)
            if sub:
                s = Chem.MolToSmiles(sub, canonical=True)
                if s: frags.append(s)
        return frags if frags else [Chem.MolToSmiles(mol, canonical=True)]
    except Exception:
        return []


# ─── Evaluation ─────────────────────────────────────────────────
def check_reconstruction(smi, frags):
    try:
        mol = Chem.MolFromSmiles(smi)
        total = mol.GetNumAtoms()
        frag_atoms = sum(Chem.MolFromSmiles(f).GetNumAtoms()
                         for f in frags if Chem.MolFromSmiles(f))
        return abs(total - frag_atoms) <= total * 0.15
    except Exception:
        return False


def evaluate(smiles_list, decomp_fn, name):
    print(f"\n--- {name} ---")
    success, fail, reconstr = 0, 0, 0
    frag_sizes, all_n_frags = [], []
    for i, smi in enumerate(smiles_list):
        if i % 1000 == 0: print(f"  {i}/{len(smiles_list)}")
        frags = decomp_fn(smi)
        if frags:
            success += 1
            frag_sizes.extend([Chem.MolFromSmiles(f).GetNumAtoms()
                                for f in frags if Chem.MolFromSmiles(f)])
            all_n_frags.append(len(frags))
            if check_reconstruction(smi, frags):
                reconstr += 1
        else:
            fail += 1
    n = len(smiles_list)
    suc = success / n
    fs = np.mean(frag_sizes) if frag_sizes else 0
    nf = np.mean(all_n_frags) if all_n_frags else 0
    rc = reconstr / success if success > 0 else 0
    print(f"  Success: {suc:.3f}  FragSize: {fs:.1f}  NumFrags: {nf:.1f}  Reconstr: {rc:.3f}")
    return {"name": name, "success_rate": suc, "mean_frag_size": float(fs),
            "mean_n_frags": float(nf), "reconstruction_rate": rc,
            "n_success": success, "n_fail": fail}


def main():
    print(f"Fiedler vs BRICS vs Random (n={N_MOLECULES}, seed={RANDOM_SEED})")
    smiles_list = load_zinc(N_MOLECULES)
    valid = [s for s in smiles_list
             if Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).GetNumAtoms() >= 4]
    smiles_list = valid[:N_MOLECULES]
    print(f"Valid: {len(smiles_list)}")

    results = [
        evaluate(smiles_list, fiedler_decompose, "Fiedler-BFS (spectral)"),
        evaluate(smiles_list, brics_decompose,   "BRICS (rule-based)"),
        evaluate(smiles_list, random_decompose,  "Random bisection"),
    ]

    print("\n" + "="*65)
    print("SUMMARY")
    print("="*65)
    print(f"{'Method':<30} {'Success':>8} {'FragSize':>10} {'#Frags':>8} {'Reconstr':>10}")
    for r in results:
        print(f"{r['name']:<30} {r['success_rate']:>8.3f} {r['mean_frag_size']:>10.1f} "
              f"{r['mean_n_frags']:>8.1f} {r['reconstruction_rate']:>10.3f}")

    with open(r"F:\accris\FBST_VAE\rebuttal\brics_comparison_results.json", "w") as f:
        json.dump({"n": N_MOLECULES, "seed": RANDOM_SEED, "results": results}, f, indent=2)
    print("\nSaved to rebuttal/brics_comparison_results.json")


if __name__ == "__main__":
    main()
