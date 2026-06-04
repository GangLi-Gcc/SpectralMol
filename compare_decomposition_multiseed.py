"""
Multi-seed decomposition experiment for statistical significance
Runs Fiedler-BFS, BRICS, Random decomposition on 5 seeds
"""

import json
import random
import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS
from scipy.linalg import eigh

SEEDS = [42, 123, 456, 789, 2024]
N_MOLECULES = 5000
MAX_FRAG_SIZE = 12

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
            return smiles[:n]
    import urllib.request, os
    os.makedirs(r"F:\accris\FBST_VAE\data", exist_ok=True)
    dest = r"F:\accris\FBST_VAE\data\zinc_train.txt"
    print("Downloading ZINC...")
    urllib.request.urlretrieve(ZINC_URL, dest)
    with open(dest) as f:
        smiles = [l.strip() for l in f if l.strip()]
    return smiles[:n]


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


def brics_decompose(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None: return []
        Chem.SanitizeMol(mol)
        frags = list(BRICS.BRICSDecompose(mol))
        clean = []
        for f in frags:
            f_clean = f.replace('[3*]', '[H]').replace('[14*]', '[H]')
            m = Chem.MolFromSmiles(f_clean)
            if m is not None:
                clean.append(Chem.MolToSmiles(m, canonical=True))
        return clean if clean else [Chem.MolToSmiles(mol, canonical=True)]
    except Exception:
        return []


def random_decompose(smi, seed):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None: return []
        Chem.SanitizeMol(mol)
        n = mol.GetNumAtoms()
        if n <= MAX_FRAG_SIZE:
            s = Chem.MolToSmiles(mol, canonical=True)
            return [s] if s else []
        rng = random.Random(seed + hash(smi) % 10000)
        idx = list(range(n))
        rng.shuffle(idx)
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


def check_reconstruction(smi, frags):
    try:
        mol = Chem.MolFromSmiles(smi)
        total = mol.GetNumAtoms()
        frag_atoms = sum(Chem.MolFromSmiles(f).GetNumAtoms()
                         for f in frags if Chem.MolFromSmiles(f))
        return abs(total - frag_atoms) <= total * 0.15
    except Exception:
        return False


def evaluate(smiles_list, decomp_fn, name, seed=None):
    success, fail, reconstr = 0, 0, 0
    frag_sizes, all_n_frags = [], []
    for smi in smiles_list:
        if seed is not None and name == "Random":
            frags = decomp_fn(smi, seed)
        else:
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
    return {"success_rate": suc, "mean_frag_size": float(fs),
            "mean_n_frags": float(nf), "reconstruction_rate": rc}


def main():
    print(f"Multi-seed decomposition experiment (N={N_MOLECULES}, seeds={SEEDS})")
    all_smiles = load_zinc(N_MOLECULES * 2)

    results = {"n_molecules": N_MOLECULES, "seeds": SEEDS, "methods": {}}

    for method_name, decomp_fn in [
        ("Fiedler-BFS", fiedler_decompose),
        ("BRICS", brics_decompose),
        ("Random", random_decompose)
    ]:
        print(f"\n=== {method_name} ===")
        method_results = []

        for seed in SEEDS:
            print(f"  Seed {seed}...")
            random.seed(seed)
            np.random.seed(seed)
            smiles_list = random.sample(all_smiles, N_MOLECULES)

            if method_name == "Random":
                res = evaluate(smiles_list, decomp_fn, method_name, seed=seed)
            else:
                res = evaluate(smiles_list, decomp_fn, method_name)

            method_results.append(res)
            print(f"    Success: {res['success_rate']:.3f}, FragSize: {res['mean_frag_size']:.1f}, "
                  f"NumFrags: {res['mean_n_frags']:.1f}, Reconstr: {res['reconstruction_rate']:.3f}")

        # Compute mean ± std
        metrics = ["success_rate", "mean_frag_size", "mean_n_frags", "reconstruction_rate"]
        summary = {}
        for metric in metrics:
            values = [r[metric] for r in method_results]
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values, ddof=1))

        results["methods"][method_name] = {
            "per_seed": method_results,
            "summary": summary
        }

        print(f"  Summary: Success={summary['success_rate_mean']:.3f}±{summary['success_rate_std']:.3f}, "
              f"FragSize={summary['mean_frag_size_mean']:.1f}±{summary['mean_frag_size_std']:.1f}, "
              f"NumFrags={summary['mean_n_frags_mean']:.2f}±{summary['mean_n_frags_std']:.2f}, "
              f"Reconstr={summary['reconstruction_rate_mean']:.3f}±{summary['reconstruction_rate_std']:.3f}")

    with open(r"F:\accris\FBST_VAE\rebuttal\multiseed_decomp_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to rebuttal/multiseed_decomp_results.json")


if __name__ == "__main__":
    main()
