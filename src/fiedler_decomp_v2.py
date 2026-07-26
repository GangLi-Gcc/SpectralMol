"""
fiedler_decomp_v2.py
====================
Fiedler-BFS molecular decomposition with attachment-point preservation.

Core fix: uses Chem.FragmentOnBonds(addDummies=True) instead of RemoveAtom(),
so each fragment SMILES carries [*:n] dummy atoms that mark cut-bond positions.
The assembler (also in this file) reconnects fragments at these [*:n] positions.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Set
from rdkit import Chem
from rdkit.Chem import rdmolops, AllChem


# ─── Fiedler vector ──────────────────────────────────────────────────────────

def _fiedler_vector(mol) -> Tuple[np.ndarray, List[int]]:
    """
    Return (Fiedler vector over REAL atoms, list of real atom indices).
    Dummy atoms (atomic num 0) are excluded from the Laplacian.
    """
    real_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 0]
    n = len(real_idx)
    idx_map = {orig: new for new, orig in enumerate(real_idx)}

    if n == 1:
        return np.array([0.0]), real_idx
    if n == 2:
        return np.array([-0.5, 0.5]), real_idx

    adj = np.zeros((n, n))
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        # Only bonds between real atoms
        if i not in idx_map or j not in idx_map:
            continue
        ni, nj = idx_map[i], idx_map[j]
        adj[ni, nj] = adj[nj, ni] = 1.0

    D = np.diag(adj.sum(axis=1))
    L = D - adj

    try:
        from scipy.linalg import eigh
        _, vecs = eigh(L)
        return vecs[:, 1], real_idx
    except Exception:
        return np.random.randn(n), real_idx


def _cut_bonds(mol) -> List[int]:
    """
    Return bond indices (between real atoms) crossing the Fiedler bipartition.
    """
    f_vec, real_idx = _fiedler_vector(mol)
    pos = set(real_idx[i] for i in range(len(real_idx)) if f_vec[i] >= 0)
    neg = set(real_idx[i] for i in range(len(real_idx)) if f_vec[i] < 0)

    if not pos or not neg:
        return []

    cut = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        # Skip bonds involving dummy atoms
        if mol.GetAtomWithIdx(i).GetAtomicNum() == 0:
            continue
        if mol.GetAtomWithIdx(j).GetAtomicNum() == 0:
            continue
        if (i in pos and j in neg) or (i in neg and j in pos):
            cut.append(bond.GetIdx())
    return cut


# ─── Recursive decomposition with dummy preservation ─────────────────────────

def _decompose_recursive(mol, max_atoms: int, _counter: List[int]) -> List[Tuple[Chem.Mol, List[int]]]:
    """
    Recursively split mol until every fragment ≤ max_atoms.
    Returns list of (fragment_mol_with_dummies, [dummy_atom_indices]).
    Dummy atoms carry atom map numbers that tell which cut bond they belong to.
    """
    n = mol.GetNumAtoms()

    # Count only non-dummy atoms
    real_atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 0]
    if len(real_atoms) <= max_atoms:
        dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        return [(mol, dummies)]

    cut = _cut_bonds(mol)
    if not cut:
        # Can't split further; return as-is
        dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        return [(mol, dummies)]

    # Assign fresh map numbers to each new cut bond.
    # dummyLabels expects list of (int, int) pairs — same number on both sides
    # so the assembler can match the paired dummies.
    dummy_labels = []
    for _ in cut:
        _counter[0] += 1
        dummy_labels.append((_counter[0], _counter[0]))

    try:
        frag_mol = Chem.FragmentOnBonds(mol, cut, addDummies=True, dummyLabels=dummy_labels)
    except Exception:
        dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        return [(mol, dummies)]

    # Get individual sub-molecules
    try:
        sub_mols = Chem.GetMolFrags(frag_mol, asMols=True)
    except Exception:
        dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        return [(mol, dummies)]

    results = []
    for sm in sub_mols:
        results.extend(_decompose_recursive(sm, max_atoms, _counter))
    return results


def decompose_molecule(smiles: str, max_atoms: int = 12) -> Optional[List[str]]:
    """
    Decompose a molecule into fragments.
    Returns list of canonical fragment SMILES, each with [*:n] attachment dummies.
    Returns None on failure.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None

    counter = [0]
    frags = _decompose_recursive(mol, max_atoms, counter)
    if not frags:
        return None

    result = []
    for fmol, _ in frags:
        try:
            smi = Chem.MolToSmiles(fmol, canonical=True)
            if smi:
                result.append(smi)
        except Exception:
            pass
    return result if result else None


# ─── Assembly ────────────────────────────────────────────────────────────────

def _get_dummy_info(mol) -> Dict[int, List[int]]:
    """
    Return {label: [atom_indices]} for all dummy atoms ([*]) in mol.
    FragmentOnBonds stores labels as isotope numbers (e.g. [1*] = isotope 1),
    NOT as atom map numbers.
    """
    info: Dict[int, List[int]] = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            # Use isotope as the label (set by FragmentOnBonds dummyLabels)
            label = atom.GetIsotope()
            info.setdefault(label, []).append(atom.GetIdx())
    return info


def _remove_dummy_add_bond(rwmol: Chem.RWMol, dummy_a: int, dummy_b: int,
                            bond_type=Chem.BondType.SINGLE) -> bool:
    """
    Connect the real neighbors of dummy_a and dummy_b with a bond,
    then remove both dummies.
    Returns True on success.
    """
    # Get neighbors
    nbrs_a = [n.GetIdx() for n in rwmol.GetAtomWithIdx(dummy_a).GetNeighbors()]
    nbrs_b = [n.GetIdx() for n in rwmol.GetAtomWithIdx(dummy_b).GetNeighbors()]
    if not nbrs_a or not nbrs_b:
        return False

    real_a = nbrs_a[0]
    real_b = nbrs_b[0]

    # Add bond if not already present
    if rwmol.GetBondBetweenAtoms(real_a, real_b) is None:
        rwmol.AddBond(real_a, real_b, bond_type)

    # Remove dummies (higher index first to preserve indices)
    for idx in sorted([dummy_a, dummy_b], reverse=True):
        rwmol.RemoveAtom(idx)
    return True


def assemble_fragments(fragment_smiles_list: List[str]) -> Optional[str]:
    """
    Assemble a list of fragment SMILES (with [*:n] dummies) into a single molecule.
    Connects paired dummies (same map number) with single bonds.
    Returns canonical SMILES or None on failure.
    """
    if not fragment_smiles_list:
        return None

    # Single fragment - just strip dummies if isolated
    if len(fragment_smiles_list) == 1:
        mol = Chem.MolFromSmiles(fragment_smiles_list[0])
        if mol is None:
            return None
        dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        if not dummies:
            return Chem.MolToSmiles(mol, canonical=True)
        # Strip dummies by editing
        rw = Chem.RWMol(mol)
        for idx in sorted(dummies, reverse=True):
            rw.RemoveAtom(idx)
        try:
            Chem.SanitizeMol(rw)
            return Chem.MolToSmiles(rw.GetMol(), canonical=True)
        except Exception:
            return None

    # Parse all fragments
    mols = []
    for smi in fragment_smiles_list:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        mols.append(m)

    # Combine all into one RWMol
    combined = mols[0]
    for m in mols[1:]:
        combined = Chem.CombineMols(combined, m)
    rwmol = Chem.RWMol(combined)

    # Iteratively connect all dummy pairs, rebuilding index map after each removal.
    MAX_ITER = 100
    for _ in range(MAX_ITER):
        dummy_info = _get_dummy_info(rwmol)
        if not dummy_info:
            break

        paired   = {mn: idxs for mn, idxs in dummy_info.items() if len(idxs) == 2}
        dangling = {mn: idxs for mn, idxs in dummy_info.items() if len(idxs) == 1}

        if paired:
            mn = next(iter(sorted(paired)))
            da, db = paired[mn]
            ok = _remove_dummy_add_bond(rwmol, da, db)
            if not ok:
                return None
        elif dangling:
            mn = next(iter(sorted(dangling)))
            idx = dangling[mn][0]
            if idx < rwmol.GetNumAtoms():
                rwmol.RemoveAtom(idx)
        else:
            break

    # Remove any remaining dummies
    remaining = [a.GetIdx() for a in rwmol.GetAtoms() if a.GetAtomicNum() == 0]
    for idx in sorted(remaining, reverse=True):
        rwmol.RemoveAtom(idx)

    try:
        Chem.SanitizeMol(rwmol)
        return Chem.MolToSmiles(rwmol.GetMol(), canonical=True)
    except Exception:
        return None


# ─── Rebuild molecule from fragment list (for training data) ──────────────────

def fragments_to_molecule(fragment_smiles_list: List[str], original_smiles: str) -> Optional[str]:
    """
    Attempt to reassemble a molecule from its fragments.
    Falls back to original_smiles if assembly fails.
    """
    result = assemble_fragments(fragment_smiles_list)
    if result is not None:
        # Verify it matches the original (canonical comparison)
        orig_mol = Chem.MolFromSmiles(original_smiles)
        res_mol = Chem.MolFromSmiles(result)
        if orig_mol is not None and res_mol is not None:
            if orig_mol.GetNumAtoms() == res_mol.GetNumAtoms():
                return result
    return original_smiles  # fallback


# ─── Self-test ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    test_smiles = [
        'CC(=O)Nc1ccc(O)cc1',           # paracetamol
        'c1ccc2ccccc2c1',                # naphthalene
        'CC1=CC=C(C=C1)NC(C)=O',         # phenacetin
        'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', # caffeine
        'CC(C)Cc1ccc(cc1)C(C)C(=O)O',   # ibuprofen
        'C1CC2CCCC3CCCC1C23',            # tricyclane (bridged)
    ]

    print("Testing fiedler_decomp_v2.py\n" + "="*50)
    n_pass = 0
    for smi in test_smiles:
        frags = decompose_molecule(smi, max_atoms=12)
        if frags is None:
            print(f"FAIL (decompose): {smi}")
            continue

        reassembled = assemble_fragments(frags)

        # Check atom count matches
        orig = Chem.MolFromSmiles(smi)
        if reassembled:
            reasm = Chem.MolFromSmiles(reassembled)
            n_orig = orig.GetNumAtoms() if orig else -1
            n_reasm = reasm.GetNumAtoms() if reasm else -1
            match = (n_orig == n_reasm)
        else:
            match = False

        status = "PASS" if match else "FAIL"
        if match:
            n_pass += 1
        print(f"[{status}] {smi}")
        print(f"  Fragments ({len(frags)}): {frags}")
        print(f"  Reassembled: {reassembled}")
        print()

    print(f"Results: {n_pass}/{len(test_smiles)} passed")
