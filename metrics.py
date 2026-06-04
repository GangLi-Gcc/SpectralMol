"""
Molecular Generation Metrics
Standard benchmark metrics for TKDE paper:
Validity, Uniqueness, Novelty, FCD, QED, LogP, SA, Tanimoto
"""

import os
import sys
import math
import numpy as np
from typing import List, Set, Dict, Optional
from collections import Counter

try:
    from rdkit import Chem
    from rdkit.Chem import QED, Descriptors, RDConfig
    from rdkit.Chem import rdMolDescriptors as rdmd
    import rdkit.Chem.Crippen as Crippen
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False

# ─────────────────────────────────────────────────────────────
# SA Score (Ertl & Schuffenhauer, 2009)
# ─────────────────────────────────────────────────────────────

def _load_sascore_model():
    """Load SA score model from RDKit contrib."""
    global _sascore_loaded, _sascore
    if '_sascore_loaded' in globals():
        return _sascore
    try:
        from rdkit.Chem import RDConfig
        sa_path = os.path.join(RDConfig.RDContribDir, 'SA_Score', 'sascorer.py')
        if os.path.exists(sa_path):
            import importlib.util
            spec = importlib.util.spec_from_file_location('sascorer', sa_path)
            _sascore = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_sascore)
            _sascore_loaded = True
            return _sascore
    except Exception:
        pass
    _sascore = None
    _sascore_loaded = True
    return None


def sa_score(mol) -> Optional[float]:
    """Compute SA score (1=easy, 10=hard). Lower is better."""
    sascorer = _load_sascore_model()
    if sascorer is None or mol is None:
        return None
    try:
        return sascorer.calculateScore(mol)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# Basic validity helpers
# ─────────────────────────────────────────────────────────────

def canonicalize(smi: str) -> Optional[str]:
    """Return canonical SMILES or None."""
    if not smi:
        return None
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def is_valid(smi: str) -> bool:
    return canonicalize(smi) is not None


# ─────────────────────────────────────────────────────────────
# Core metrics
# ─────────────────────────────────────────────────────────────

def compute_validity(smiles_list: List[str]) -> Dict:
    n = len(smiles_list)
    valid_canonical = [canonicalize(s) for s in smiles_list]
    valid = [s for s in valid_canonical if s is not None]
    return {'validity': len(valid) / n if n > 0 else 0.0,
            'n_valid': len(valid), 'n_total': n,
            'valid_canonical': valid}


def compute_uniqueness(valid_canonical: List[str], n: int = None) -> float:
    subset = valid_canonical[:n] if n else valid_canonical
    if not subset:
        return 0.0
    return len(set(subset)) / len(subset)


def compute_novelty(valid_canonical: List[str], train_set: Set[str]) -> float:
    if not valid_canonical:
        return 0.0
    novel = sum(1 for s in valid_canonical if s not in train_set)
    return novel / len(valid_canonical)


def compute_internal_diversity(valid_canonical: List[str],
                                n_sample: int = 1000) -> float:
    """
    Internal diversity: average pairwise Tanimoto distance among generated mols.
    Sampled to bound computation.
    """
    try:
        from rdkit.Chem import AllChem
        from rdkit import DataStructs
        mols = [Chem.MolFromSmiles(s) for s in valid_canonical if s]
        mols = [m for m in mols if m is not None]
        if len(mols) < 2:
            return 0.0
        # Sample
        import random
        sample = random.sample(mols, min(n_sample, len(mols)))
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in sample]
        sims = []
        for i in range(len(fps)):
            for j in range(i+1, min(i+50, len(fps))):  # limit pairs
                sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
        return 1.0 - (sum(sims) / len(sims)) if sims else 0.0
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────
# Drug-likeness properties
# ─────────────────────────────────────────────────────────────

def compute_property_stats(valid_canonical: List[str]) -> Dict:
    """
    Compute QED, LogP, SA, MW, Lipinski stats over valid molecules.
    """
    qed_scores = []
    logp_scores = []
    sa_scores = []
    mw_scores = []
    lipinski_ok = 0

    for smi in valid_canonical:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            # QED
            qed_scores.append(QED.qed(mol))
            # LogP
            logp_scores.append(Crippen.MolLogP(mol))
            # MW
            mw = Descriptors.ExactMolWt(mol)
            mw_scores.append(mw)
            # SA
            sa = sa_score(mol)
            if sa is not None:
                sa_scores.append(sa)
            # Lipinski: MW<500, LogP<5, HBD<5, HBA<10
            hbd = rdmd.CalcNumHBD(mol)
            hba = rdmd.CalcNumHBA(mol)
            logp = Crippen.MolLogP(mol)
            if mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10:
                lipinski_ok += 1
        except Exception:
            continue

    def _stats(arr):
        if not arr:
            return {'mean': None, 'std': None, 'median': None}
        a = np.array(arr)
        return {'mean': float(np.mean(a)), 'std': float(np.std(a)),
                'median': float(np.median(a))}

    return {
        'qed': _stats(qed_scores),
        'logp': _stats(logp_scores),
        'sa': _stats(sa_scores),
        'mw': _stats(mw_scores),
        'lipinski_ratio': lipinski_ok / len(valid_canonical) if valid_canonical else 0.0,
    }


# ─────────────────────────────────────────────────────────────
# FCD
# ─────────────────────────────────────────────────────────────

def compute_fcd(generated: List[str], reference: List[str]) -> Optional[float]:
    """FCD using fcd_torch. Lower is better (0 = identical distributions)."""
    try:
        import fcd as fcd_module
        valid_gen = [s for s in generated if is_valid(s)]
        valid_ref = [s for s in reference if is_valid(s)]
        if len(valid_gen) < 2 or len(valid_ref) < 2:
            return None
        score = fcd_module.get_fcd(valid_gen, valid_ref)
        return float(score)
    except ImportError:
        return None
    except Exception as e:
        print(f"FCD error: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Nearest-Neighbor Tanimoto (vs train)
# ─────────────────────────────────────────────────────────────

def compute_nearest_neighbor_similarity(
        gen_smiles: List[str],
        ref_smiles: List[str],
        n_gen_sample: int = 500,
        n_ref_sample: int = 5000) -> Dict:
    """
    For each generated mol, find nearest-neighbor Tanimoto in reference.
    Useful for novelty audit: median NN sim should be < 0.4 for genuinely novel mols.
    """
    try:
        from rdkit.Chem import AllChem
        from rdkit import DataStructs
        import random

        gen_mols = [Chem.MolFromSmiles(s) for s in gen_smiles if is_valid(s)]
        ref_mols = [Chem.MolFromSmiles(s) for s in ref_smiles if is_valid(s)]
        gen_sample = random.sample(gen_mols, min(n_gen_sample, len(gen_mols)))
        ref_sample = random.sample(ref_mols, min(n_ref_sample, len(ref_mols)))

        gen_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in gen_sample]
        ref_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in ref_sample]

        nn_sims = []
        for gfp in gen_fps:
            sims = DataStructs.BulkTanimotoSimilarity(gfp, ref_fps)
            nn_sims.append(max(sims))

        nn_sims = np.array(nn_sims)
        return {
            'nn_sim_mean': float(np.mean(nn_sims)),
            'nn_sim_median': float(np.median(nn_sims)),
            'nn_sim_p90': float(np.percentile(nn_sims, 90)),
        }
    except Exception:
        return {'nn_sim_mean': None, 'nn_sim_median': None, 'nn_sim_p90': None}


# ─────────────────────────────────────────────────────────────
# Full benchmark
# ─────────────────────────────────────────────────────────────

def run_full_benchmark(
        generated_smiles: List[str],
        train_smiles: List[str],
        reference_smiles: List[str],
        n_unique_at: List[int] = [1000, 10000],
        verbose: bool = True) -> Dict:
    """
    Run the full standard benchmark and return a results dict.
    Generated SMILES compared against train (for novelty) and reference (for FCD).
    """
    results = {}

    # 1. Validity
    val_res = compute_validity(generated_smiles)
    valid_canonical = val_res['valid_canonical']
    results['validity'] = val_res['validity']
    results['n_valid'] = val_res['n_valid']
    results['n_total'] = val_res['n_total']

    if verbose:
        print(f"  Validity:     {results['validity']:.4f} "
              f"({results['n_valid']}/{results['n_total']})")

    # 2. Uniqueness at various scales
    for n in n_unique_at:
        key = f'uniqueness_{n//1000}k'
        u = compute_uniqueness(valid_canonical, n=n)
        results[key] = u
        if verbose:
            print(f"  Uniqueness@{n//1000}k: {u:.4f}")

    results['uniqueness_all'] = compute_uniqueness(valid_canonical)
    if verbose:
        print(f"  Uniqueness@all ({len(valid_canonical)}): "
              f"{results['uniqueness_all']:.4f}")

    # 3. Novelty
    train_set = set()
    for s in train_smiles:
        c = canonicalize(s)
        if c:
            train_set.add(c)
    results['novelty'] = compute_novelty(valid_canonical, train_set)
    if verbose:
        print(f"  Novelty:      {results['novelty']:.4f}")

    # 4. Internal diversity
    results['int_diversity'] = compute_internal_diversity(valid_canonical)
    if verbose:
        print(f"  Int.Diversity:{results['int_diversity']:.4f}")

    # 5. Property stats
    prop = compute_property_stats(valid_canonical[:5000])  # limit for speed
    results['properties'] = prop
    if verbose:
        if prop['qed']['mean'] is not None:
            print(f"  QED:          {prop['qed']['mean']:.4f} ± {prop['qed']['std']:.4f}")
        if prop['logp']['mean'] is not None:
            print(f"  LogP:         {prop['logp']['mean']:.4f} ± {prop['logp']['std']:.4f}")
        if prop['sa']['mean'] is not None:
            print(f"  SA Score:     {prop['sa']['mean']:.4f} ± {prop['sa']['std']:.4f}")
        print(f"  Lipinski:     {prop['lipinski_ratio']:.4f}")

    # 6. FCD
    fcd = compute_fcd(generated_smiles, reference_smiles)
    results['fcd'] = fcd
    if verbose:
        print(f"  FCD:          {fcd:.4f}" if fcd is not None else "  FCD:          N/A")

    # 7. NN similarity
    nn = compute_nearest_neighbor_similarity(generated_smiles, train_smiles)
    results.update(nn)
    if verbose and nn['nn_sim_median'] is not None:
        print(f"  NN-Sim(med):  {nn['nn_sim_median']:.4f}")

    return results
