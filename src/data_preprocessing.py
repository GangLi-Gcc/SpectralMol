"""
ZINC-250K Data Preprocessing for FBST-VAE
- Download ZINC-250K if not present
- Build fragment vocabulary via Fiedler-BFS decomposition
- Produce train/val splits as preprocessed .pt files
"""

import os
import sys
import json
import pickle
import random
import argparse
from collections import Counter
from typing import List, Dict, Tuple, Optional

import torch
import numpy as np


# ─────────────────────────────────────────────────────────────
# RDKit imports
# ─────────────────────────────────────────────────────────────

try:
    from rdkit import Chem
    from rdkit.Chem import rdmolops
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False
    print("[WARNING] RDKit not found. Preprocessing will fail.")


# ─────────────────────────────────────────────────────────────
# Fiedler-BFS decomposition
# ─────────────────────────────────────────────────────────────

def compute_fiedler_vector(adj_matrix: np.ndarray) -> np.ndarray:
    """Compute Fiedler vector (2nd smallest Laplacian eigenvector)."""
    n = adj_matrix.shape[0]
    if n == 1:
        return np.array([0.0])
    if n == 2:
        return np.array([-0.5, 0.5])

    D = np.diag(adj_matrix.sum(axis=1))
    L = D - adj_matrix

    try:
        from scipy.linalg import eigh
        eigenvalues, eigenvectors = eigh(L)
        # Second smallest (index 1)
        return eigenvectors[:, 1]
    except Exception:
        # Fallback: random sign partition
        return np.random.randn(n)


def fiedler_bfs_decompose(mol, min_fragment_size: int = 3, max_depth: int = 10):
    """
    Recursively decompose a molecule into fragments using Fiedler vector sign splitting.
    Returns list of fragment SMILES.
    """
    if mol is None:
        return []

    n = mol.GetNumAtoms()

    # Base case: small enough to be a leaf fragment
    if n <= min_fragment_size:
        smi = Chem.MolToSmiles(mol, canonical=True)
        return [smi] if smi else []

    # Build adjacency matrix
    adj = np.zeros((n, n))
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adj[i, j] = 1
        adj[j, i] = 1

    # Compute Fiedler vector
    f = compute_fiedler_vector(adj)

    # Partition by sign
    pos_atoms = [i for i in range(n) if f[i] >= 0]
    neg_atoms = [i for i in range(n) if f[i] < 0]

    # Degenerate case: all atoms on one side
    if len(pos_atoms) == 0 or len(neg_atoms) == 0:
        smi = Chem.MolToSmiles(mol, canonical=True)
        return [smi] if smi else []

    # Extract sub-molecules
    fragments = []
    for atom_set in [pos_atoms, neg_atoms]:
        try:
            edit_mol = Chem.RWMol(mol)
            # Remove atoms not in atom_set (in reverse order to preserve indices)
            remove = sorted([i for i in range(n) if i not in atom_set], reverse=True)
            for idx in remove:
                edit_mol.RemoveAtom(idx)
            sub_mol = edit_mol.GetMol()
            if sub_mol.GetNumAtoms() > 0:
                Chem.SanitizeMol(sub_mol)
                fragments.extend(fiedler_bfs_decompose(sub_mol, min_fragment_size, max_depth - 1))
        except Exception:
            # If decomposition fails, use whole fragment
            try:
                smi = Chem.MolToSmiles(mol, canonical=True)
                if smi:
                    fragments.append(smi)
            except Exception:
                pass
            break

    return fragments if fragments else []


def smiles_to_fragments(smiles: str, min_fragment_size: int = 3) -> List[str]:
    """Convert SMILES to list of fragment SMILES via Fiedler-BFS decomposition."""
    if not HAS_RDKIT:
        return []
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return []
        Chem.SanitizeMol(mol)
        return fiedler_bfs_decompose(mol, min_fragment_size=min_fragment_size)
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────
# Vocabulary building
# ─────────────────────────────────────────────────────────────

SPECIAL_TOKENS = ['<PAD>', '<SOS>', '<EOS>', '<UNK>']


def build_vocabulary(smiles_list: List[str], min_freq: int = 2,
                     max_vocab: int = 5000, min_fragment_size: int = 3) -> Dict[str, int]:
    """
    Build fragment vocabulary from a list of SMILES.
    Returns {fragment_smiles: index}.
    """
    print(f"Building vocabulary from {len(smiles_list)} SMILES...")
    counter = Counter()

    for i, smi in enumerate(smiles_list):
        if i % 10000 == 0:
            print(f"  Processing {i}/{len(smiles_list)}...", end='\r')
        frags = smiles_to_fragments(smi, min_fragment_size)
        # Also add whole molecule as a possible fragment
        counter.update(frags)
        if not frags:
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    canonical = Chem.MolToSmiles(mol, canonical=True)
                    counter[canonical] += 1
            except Exception:
                pass

    print(f"\n  Total unique fragments: {len(counter)}")

    # Filter by frequency
    filtered = [(frag, cnt) for frag, cnt in counter.most_common() if cnt >= min_freq]
    filtered = filtered[:max_vocab - len(SPECIAL_TOKENS)]

    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for frag, _ in filtered:
        vocab[frag] = len(vocab)

    print(f"  Vocabulary size: {len(vocab)} (min_freq={min_freq})")
    return vocab


# ─────────────────────────────────────────────────────────────
# Molecule → Tree structure
# ─────────────────────────────────────────────────────────────

def smiles_to_tree_structure(smiles: str, vocab: Dict[str, int],
                             min_fragment_size: int = 3) -> Optional[Dict]:
    """
    Convert SMILES to tree structure dict:
    {
        'node_labels': [vocab_idx, ...],
        'tree_tokens': [vocab_idx, ...],
        'fragment_tokens': [vocab_idx, ...],
        'tree_structure': {'node_labels': [...], 'nodes': [...], 'edges': [...]}
    }
    Returns None if conversion fails.
    """
    if not HAS_RDKIT:
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
    except Exception:
        return None

    fragments = smiles_to_fragments(smiles, min_fragment_size)

    if not fragments:
        # Fallback: whole molecule
        canonical = Chem.MolToSmiles(mol, canonical=True)
        fragments = [canonical]

    # Map fragments to vocab indices
    node_labels = []
    for frag in fragments:
        idx = vocab.get(frag, vocab.get('<UNK>', 3))
        node_labels.append(idx)

    # Build simple chain tree structure
    n = len(node_labels)
    nodes = list(range(n))
    edges = [(i, i + 1) for i in range(n - 1)]

    tree_structure = {
        'node_labels': node_labels,
        'nodes': nodes,
        'edges': edges
    }

    return {
        'node_labels': node_labels,
        'tree_tokens': node_labels,
        'fragment_tokens': node_labels,
        'tree_structure': tree_structure,
        'smiles': smiles
    }


# ─────────────────────────────────────────────────────────────
# ZINC-250K loading
# ─────────────────────────────────────────────────────────────

ZINC_TRAIN_URL = "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"

ZINC_SPLITS_URL_BASE = "https://raw.githubusercontent.com/wengong-jin/icml18-jtnn/master/data/zinc/"


def download_zinc(data_dir: str) -> Tuple[List[str], List[str]]:
    """Download or load ZINC-250K train/val SMILES."""
    os.makedirs(data_dir, exist_ok=True)
    train_file = os.path.join(data_dir, 'zinc_train.txt')
    val_file = os.path.join(data_dir, 'zinc_val.txt')

    if os.path.exists(train_file) and os.path.exists(val_file):
        print("Loading cached ZINC-250K splits...")
        with open(train_file) as f:
            train_smiles = [line.strip() for line in f if line.strip()]
        with open(val_file) as f:
            val_smiles = [line.strip() for line in f if line.strip()]
        print(f"  Train: {len(train_smiles)}, Val: {len(val_smiles)}")
        return train_smiles, val_smiles

    print("Downloading ZINC-250K...")
    import urllib.request

    # Try JT-VAE splits first (most commonly used in literature)
    for split, filename in [('train', 'train.txt'), ('valid', 'valid.txt')]:
        url = ZINC_SPLITS_URL_BASE + filename
        local = os.path.join(data_dir, f'zinc_{split if split == "train" else "val"}.txt')
        try:
            print(f"  Downloading {url}...")
            urllib.request.urlretrieve(url, local)
        except Exception as e:
            print(f"  Failed: {e}")
            # Create minimal placeholder
            with open(local, 'w') as f:
                f.write("CCO\nCCN\nCCC\n")

    with open(train_file) as f:
        train_smiles = [line.strip() for line in f if line.strip()]
    with open(val_file) as f:
        val_smiles = [line.strip() for line in f if line.strip()]

    print(f"  Train: {len(train_smiles)}, Val: {len(val_smiles)}")
    return train_smiles, val_smiles


# ─────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────

class ZINCDataset(torch.utils.data.Dataset):
    """ZINC-250K dataset returning tree-structured items."""

    def __init__(self, smiles_list: List[str], vocab: Dict[str, int],
                 min_fragment_size: int = 3, cache_path: str = None):
        self.vocab = vocab
        self.min_fragment_size = min_fragment_size
        self.items = []

        if cache_path and os.path.exists(cache_path):
            print(f"Loading cached dataset from {cache_path}...")
            self.items = torch.load(cache_path, weights_only=False)
            print(f"  Loaded {len(self.items)} items.")
            return

        print(f"Preprocessing {len(smiles_list)} SMILES...")
        failed = 0
        for i, smi in enumerate(smiles_list):
            if i % 10000 == 0:
                print(f"  {i}/{len(smiles_list)} (failed: {failed})", end='\r')
            item = smiles_to_tree_structure(smi, vocab, min_fragment_size)
            if item is not None:
                self.items.append(item)
            else:
                failed += 1

        print(f"\n  Done. {len(self.items)} valid, {failed} failed.")

        if cache_path:
            print(f"Saving cache to {cache_path}...")
            torch.save(self.items, cache_path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ─────────────────────────────────────────────────────────────
# Main: run preprocessing
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='FBST-VAE Data Preprocessing')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Directory to store/load data')
    parser.add_argument('--min_freq', type=int, default=2,
                        help='Minimum fragment frequency for vocabulary')
    parser.add_argument('--max_vocab', type=int, default=5000,
                        help='Maximum vocabulary size')
    parser.add_argument('--min_fragment_size', type=int, default=3,
                        help='Minimum atoms to be a leaf fragment')
    parser.add_argument('--sanity', action='store_true',
                        help='Run on first 1000 molecules only (sanity check)')
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)

    # Download/load ZINC
    train_smiles, val_smiles = download_zinc(args.data_dir)

    if args.sanity:
        train_smiles = train_smiles[:1000]
        val_smiles = val_smiles[:200]
        print(f"[SANITY] Using {len(train_smiles)} train, {len(val_smiles)} val")

    # Build vocabulary from training data
    vocab_path = os.path.join(args.data_dir, 'vocab.json')
    if os.path.exists(vocab_path):
        print(f"Loading existing vocabulary from {vocab_path}...")
        with open(vocab_path) as f:
            vocab = json.load(f)
        print(f"  Vocabulary size: {len(vocab)}")
    else:
        vocab = build_vocabulary(
            train_smiles,
            min_freq=args.min_freq,
            max_vocab=args.max_vocab,
            min_fragment_size=args.min_fragment_size
        )
        with open(vocab_path, 'w') as f:
            json.dump(vocab, f, indent=2)
        print(f"Vocabulary saved to {vocab_path}")

    # Preprocess datasets
    suffix = '_sanity' if args.sanity else ''
    train_cache = os.path.join(args.data_dir, f'train{suffix}.pt')
    val_cache = os.path.join(args.data_dir, f'val{suffix}.pt')

    train_dataset = ZINCDataset(
        train_smiles, vocab,
        min_fragment_size=args.min_fragment_size,
        cache_path=train_cache
    )
    val_dataset = ZINCDataset(
        val_smiles, vocab,
        min_fragment_size=args.min_fragment_size,
        cache_path=val_cache
    )

    print(f"\nPreprocessing complete!")
    print(f"  Train: {len(train_dataset)} molecules")
    print(f"  Val:   {len(val_dataset)} molecules")
    print(f"  Vocab: {len(vocab)} fragments")

    # Print sample
    if len(train_dataset) > 0:
        sample = train_dataset[0]
        print(f"\nSample item:")
        print(f"  SMILES: {sample['smiles']}")
        print(f"  Fragment count: {len(sample['node_labels'])}")
        print(f"  Fragment labels: {sample['node_labels'][:5]}...")


if __name__ == '__main__':
    main()
