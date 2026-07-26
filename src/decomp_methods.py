"""
decomp_methods.py
=================
Matched-protocol molecular decomposition for the controlled comparison.

Every method returns a list of fragment SMILES that carry paired [n*] isotope
dummy atoms, so the SAME assembler (fiedler_decomp_v2.assemble_fragments) and the
SAME Tree-VAE pipeline can be reused verbatim. The ONLY thing that varies across
methods is *which bonds are cut*:

  - fiedler : recursive spectral (Fiedler-vector sign) bisection until <= max_atoms
  - brics   : all BRICS breakable bonds (Degen et al. 2008), cut in one pass
  - jt      : junction-tree-style — cut every acyclic (non-ring) single bond,
              leaving ring systems / linkers intact (the SSSR clustering essence)

This isolates the decomposition *strategy* with everything downstream held fixed.
"""
from typing import List, Optional
from rdkit import Chem
from rdkit.Chem import BRICS

# reuse the verified Fiedler decomposition + assembler
from fiedler_decomp_v2 import decompose_molecule as _fiedler_decompose


def _frag_on_bonds(mol, cut_bond_idxs: List[int]) -> Optional[List[str]]:
    """Cut the given bonds with unique paired isotope dummies; return fragment SMILES."""
    if not cut_bond_idxs:
        # nothing to cut -> single fragment (dummies stripped downstream)
        smi = Chem.MolToSmiles(mol, canonical=True)
        return [smi] if smi else None
    dummy_labels = [(k + 1, k + 1) for k in range(len(cut_bond_idxs))]
    try:
        fmol = Chem.FragmentOnBonds(mol, cut_bond_idxs, addDummies=True,
                                    dummyLabels=dummy_labels)
        subs = Chem.GetMolFrags(fmol, asMols=True, sanitizeFrags=False)
    except Exception:
        return None
    out = []
    for sm in subs:
        try:
            smi = Chem.MolToSmiles(sm, canonical=True)
            if smi:
                out.append(smi)
        except Exception:
            pass
    return out or None


def _brics_cut_bonds(mol) -> List[int]:
    """Bond indices for all BRICS breakable bonds."""
    idxs = []
    for (a1, a2), _ in BRICS.FindBRICSBonds(mol):
        b = mol.GetBondBetweenAtoms(a1, a2)
        if b is not None:
            idxs.append(b.GetIdx())
    return sorted(set(idxs))


def _jt_cut_bonds(mol) -> List[int]:
    """Junction-tree-style cut set: every acyclic single bond (non-ring)."""
    idxs = []
    for b in mol.GetBonds():
        if (not b.IsInRing()) and b.GetBondType() == Chem.BondType.SINGLE:
            # keep terminal bonds too small to matter? cut all non-ring single bonds
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            # do not cut bonds to explicit dummies (none here)
            if a1.GetAtomicNum() == 0 or a2.GetAtomicNum() == 0:
                continue
            idxs.append(b.GetIdx())
    return sorted(set(idxs))


def decompose(smiles: str, method: str = "fiedler", max_atoms: int = 12) -> Optional[List[str]]:
    method = method.lower()
    if method == "fiedler":
        return _fiedler_decompose(smiles, max_atoms=max_atoms)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None

    if method == "brics":
        return _frag_on_bonds(mol, _brics_cut_bonds(mol))
    if method == "jt":
        return _frag_on_bonds(mol, _jt_cut_bonds(mol))
    raise ValueError(f"unknown method: {method}")


if __name__ == "__main__":
    tests = [
        "CC(=O)Nc1ccc(O)cc1",            # paracetamol
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",    # ibuprofen
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
        "C1CC2CCCC3CCCC1C23",            # bridged tricyclic
    ]
    from fiedler_decomp_v2 import assemble_fragments
    for smi in tests:
        print("SMILES:", smi)
        for m in ("fiedler", "brics", "jt"):
            f = decompose(smi, m)
            r = assemble_fragments(f) if f else None
            ok = "OK" if (r and Chem.MolFromSmiles(r) and
                          Chem.MolFromSmiles(r).GetNumAtoms() ==
                          Chem.MolFromSmiles(smi).GetNumAtoms()) else "diff"
            print(f"  {m:8s} nfrag={len(f) if f else 0:2d} [{ok}] {f}")
        print()
