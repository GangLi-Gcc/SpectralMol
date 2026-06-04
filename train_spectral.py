"""
SpectralMol Training Script
Trains property-conditioned FBST-VAE (SpectralMol) with full experimental suite.

Experiment modes:
  --mode full      : Train SpectralMol (property-conditioned, default)
  --mode ablation  : Ablation variants (no_cond, no_mmd, small_latent)
  --mode baseline  : Compare unconditional model
"""

import os
import sys
import json
import time
import argparse
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_mol import SpectralMol, SpectralMolConfig, smiles_to_properties, PROPERTY_DIM
from data_preprocessing import ZINCDataset


# ─────────────────────────────────────────────────────────────
# Seed
# ─────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────
# Dataset with property annotations
# ─────────────────────────────────────────────────────────────

class ZINCWithPropertiesDataset(Dataset):
    """
    Wraps ZINCDataset items and adds precomputed property vectors.
    """
    def __init__(self, items, prop_cache_path=None):
        self.items = items
        self.props = None

        if prop_cache_path and os.path.exists(prop_cache_path):
            print(f"Loading property cache from {prop_cache_path}...")
            self.props = torch.load(prop_cache_path, weights_only=False)
            print(f"  Loaded {len(self.props)} property vectors.")
        elif items:
            print("Computing molecular properties (this may take a while)...")
            self.props = self._compute_props(items, prop_cache_path)

    def _compute_props(self, items, save_path=None):
        props = []
        failed = 0
        for i, item in enumerate(items):
            if i % 10000 == 0:
                print(f"  {i}/{len(items)}", end='\r')
            smi = item.get('smiles', '')
            p = smiles_to_properties(smi) if smi else None
            if p is None:
                p = torch.zeros(PROPERTY_DIM)
                failed += 1
            props.append(p)
        print(f"\n  Done. {failed} failed, using zeros.")
        if save_path:
            torch.save(props, save_path)
        return props

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        p = self.props[idx] if self.props else torch.zeros(PROPERTY_DIM)
        return {**item, 'prop_vector': p}


# ─────────────────────────────────────────────────────────────
# Collate
# ─────────────────────────────────────────────────────────────

def collate_fn_with_props(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    tree_tokens = [b.get('tree_tokens', []) for b in batch]
    tree_structures = [b.get('tree_structure', {}) for b in batch]
    prop_vectors = [b.get('prop_vector', torch.zeros(PROPERTY_DIM)) for b in batch]

    max_len = max((len(t) for t in tree_tokens), default=1)
    padded = [t + [0]*(max_len - len(t)) for t in tree_tokens]

    return {
        'tree_tokens': torch.tensor(padded, dtype=torch.long),
        'tree_structure': tree_structures,
        'properties': torch.stack(prop_vectors).float(),
    }


# ─────────────────────────────────────────────────────────────
# KL annealing
# ─────────────────────────────────────────────────────────────

def kl_weight(epoch, warmup=10, max_w=0.01):
    return max_w if epoch >= warmup else max_w * epoch / warmup


# ─────────────────────────────────────────────────────────────
# Train / val epoch
# ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device, kl_w,
                mmd_w, prop_w, clip_grad=1.0, use_props=True):
    model.train()
    totals = {'loss': 0, 'recon': 0, 'kl': 0, 'mmd': 0, 'prop': 0}
    n = 0

    for batch in loader:
        if batch is None:
            continue

        batch['tree_tokens'] = batch['tree_tokens'].to(device)
        if use_props and 'properties' in batch:
            batch['properties'] = batch['properties'].to(device)
        else:
            batch.pop('properties', None)

        losses = model(batch)
        loss = (losses['recon']
                + kl_w  * losses['kl']
                + mmd_w * losses['mmd']
                + prop_w * losses['prop'])

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        for k in totals:
            totals[k] += (loss if k == 'loss' else losses.get(k, torch.tensor(0.))).item()
        n += 1

    return {k: v/n for k, v in totals.items()} if n > 0 else totals


@torch.no_grad()
def val_epoch(model, loader, device, kl_w, mmd_w, prop_w, use_props=True):
    model.eval()
    totals = {'loss': 0, 'recon': 0, 'kl': 0}
    n = 0

    for batch in loader:
        if batch is None:
            continue

        batch['tree_tokens'] = batch['tree_tokens'].to(device)
        if use_props and 'properties' in batch:
            batch['properties'] = batch['properties'].to(device)
        else:
            batch.pop('properties', None)

        losses = model(batch)
        loss = losses['recon'] + kl_w*losses['kl'] + mmd_w*losses['mmd'] + prop_w*losses['prop']
        totals['loss'] += loss.item()
        totals['recon'] += losses['recon'].item()
        totals['kl'] += losses['kl'].item()
        n += 1

    return {k: v/n for k, v in totals.items()} if n > 0 else totals


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='SpectralMol Training')
    # Data
    parser.add_argument('--data_dir',    type=str, default='./data_full')
    parser.add_argument('--output_dir',  type=str, default='./output_spectral')
    parser.add_argument('--run_name',    type=str, default='spectral_mol',
                        help='Name for this experiment run')
    # Model
    parser.add_argument('--vocab_size',  type=int, default=5000)
    parser.add_argument('--latent_dim',  type=int, default=128)
    parser.add_argument('--hidden_dim',  type=int, default=450)
    # Training
    parser.add_argument('--epochs',      type=int, default=30)
    parser.add_argument('--batch_size',  type=int, default=32)
    parser.add_argument('--lr',          type=float, default=1e-3)
    parser.add_argument('--seed',        type=int, default=42)
    # Loss weights
    parser.add_argument('--kl_max',      type=float, default=0.01)
    parser.add_argument('--kl_warmup',   type=int,   default=10)
    parser.add_argument('--mmd_weight',  type=float, default=1.0)
    parser.add_argument('--prop_weight', type=float, default=0.5)
    parser.add_argument('--cond_dropout',type=float, default=0.1)
    # Experiment mode
    parser.add_argument('--no_cond',     action='store_true',
                        help='Ablation: disable property conditioning')
    parser.add_argument('--no_mmd',      action='store_true',
                        help='Ablation: disable MMD regularization')
    # Misc
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--sanity',      action='store_true',
                        help='Sanity check: 500 molecules, 2 epochs')
    args = parser.parse_args()

    set_seed(args.seed)
    run_dir = os.path.join(args.output_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    use_props = not args.no_cond
    mmd_w = 0.0 if args.no_mmd else args.mmd_weight
    if args.no_cond:
        args.prop_weight = 0.0

    print(f"Run: {args.run_name}")
    print(f"Device: {device}")
    print(f"Props: {use_props}, MMD: {not args.no_mmd}, "
          f"kl_max={args.kl_max}, prop_w={args.prop_weight}")

    # ── Load vocab ──────────────────────────────────────────
    vocab_path = os.path.join(args.data_dir, 'vocab.json')
    with open(vocab_path) as f:
        import json as _j
        vocab = _j.load(f)
    vocab_size = len(vocab)
    print(f"Vocab size: {vocab_size}")

    # ── Load data ───────────────────────────────────────────
    suffix = '_sanity' if args.sanity else ''
    train_cache = os.path.join(args.data_dir, f'train{suffix}.pt')
    val_cache   = os.path.join(args.data_dir, f'val{suffix}.pt')

    print("Loading data...")
    train_items = torch.load(train_cache, weights_only=False)
    val_items   = torch.load(val_cache,   weights_only=False) if os.path.exists(val_cache) else []

    if args.sanity:
        train_items = train_items[:500]
        val_items   = val_items[:100]
        args.epochs = 2

    # Wrap with property annotations
    prop_cache_train = os.path.join(args.data_dir, f'train_props{suffix}.pt')
    prop_cache_val   = os.path.join(args.data_dir, f'val_props{suffix}.pt')
    train_ds = ZINCWithPropertiesDataset(train_items, prop_cache_train if use_props else None)
    val_ds   = ZINCWithPropertiesDataset(val_items,   prop_cache_val   if use_props else None)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_fn_with_props,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_fn_with_props,
                              num_workers=args.num_workers)

    # ── Build model ─────────────────────────────────────────
    config = SpectralMolConfig(
        vocab_size=vocab_size,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        cond_dropout=args.cond_dropout if use_props else 0.0,
    )
    model = SpectralMol(config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    # ── Training loop ────────────────────────────────────────
    best_val = float('inf')
    best_path = os.path.join(run_dir, 'best_model.pt')
    history = []

    print(f"\nTraining for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        kl_w = kl_weight(epoch-1, args.kl_warmup, args.kl_max)
        t0 = time.time()

        tr = train_epoch(model, train_loader, optimizer, device,
                         kl_w, mmd_w, args.prop_weight,
                         use_props=use_props)
        vl = val_epoch(model, val_loader, device,
                       kl_w, mmd_w, args.prop_weight,
                       use_props=use_props)

        elapsed = time.time() - t0
        scheduler.step(vl['loss'])

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"tr_loss={tr['loss']:.4f} (r={tr['recon']:.4f} "
              f"kl={tr['kl']:.4f} mmd={tr['mmd']:.4f} "
              f"prop={tr['prop']:.4f}) | "
              f"val={vl['loss']:.4f} | kl_w={kl_w:.4f} | {elapsed:.0f}s")

        row = {'epoch': epoch, 'kl_weight': kl_w, **tr,
               **{f'val_{k}': v for k, v in vl.items()}}
        history.append(row)

        if vl['loss'] < best_val:
            best_val = vl['loss']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'config': {
                    'vocab_size': vocab_size,
                    'latent_dim': args.latent_dim,
                    'hidden_dim': args.hidden_dim,
                    'run_name':   args.run_name,
                    'use_props':  use_props,
                    'no_mmd':     args.no_mmd,
                },
                'best_val_loss': best_val,
            }, best_path)
            print(f"  ✓ New best (val={best_val:.4f})")

    # ── Save ─────────────────────────────────────────────────
    with open(os.path.join(run_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(run_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    print(f"\nDone. Best val loss: {best_val:.4f}")
    print(f"Model saved: {best_path}")


if __name__ == '__main__':
    main()
