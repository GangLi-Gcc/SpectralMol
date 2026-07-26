"""
preprocess_fast.py
==================
Parallel, method-parameterized preprocessing for the matched-protocol Q2 study.

Produces, for a chosen decomposition method, the SAME artifacts as
data_preprocessing_v2.py (vocab.json, train.pt, val.pt) with an identical item
schema, so train_spectral.py / eval_spectral.py run unchanged. Decomposition is
parallelized across CPU cores (each molecule decomposed exactly once).

Usage:
  python preprocess_fast.py --method fiedler --src_dir data_full --out_dir data_fiedler
  python preprocess_fast.py --method brics   --src_dir data_full --out_dir data_brics
  python preprocess_fast.py --method jt      --src_dir data_full --out_dir data_jt
"""
import os, sys, json, argparse, time
from collections import Counter
from multiprocessing import Pool

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decomp_methods import decompose

SPECIAL = ['<PAD>', '<SOS>', '<EOS>', '<UNK>']
_METHOD = "fiedler"
_MAXATOMS = 12


def _init(method, max_atoms):
    global _METHOD, _MAXATOMS
    _METHOD, _MAXATOMS = method, max_atoms


def _decomp_one(smi):
    try:
        frags = decompose(smi, _METHOD, _MAXATOMS)
    except Exception:
        frags = None
    return smi, frags


def parallel_decompose(smiles_list, method, max_atoms, nproc):
    out = []
    with Pool(nproc, initializer=_init, initargs=(method, max_atoms)) as pool:
        for i, (smi, frags) in enumerate(pool.imap(_decomp_one, smiles_list, chunksize=200)):
            if i % 20000 == 0:
                print(f"  decomposed {i}/{len(smiles_list)}", flush=True)
            out.append((smi, frags))
    return out


def build_vocab(decomp_pairs, min_freq, max_vocab):
    counter = Counter()
    n_fail = 0
    for smi, frags in decomp_pairs:
        if frags:
            counter.update(frags)
        else:
            n_fail += 1
    kept = [(f, c) for f, c in counter.most_common() if c >= min_freq]
    kept = kept[: max_vocab - len(SPECIAL)]
    vocab = {t: i for i, t in enumerate(SPECIAL)}
    for f, _ in kept:
        vocab[f] = len(vocab)
    return vocab, len(counter), n_fail


def to_items(decomp_pairs, vocab):
    unk = vocab.get('<UNK>', 3)
    items = []
    for smi, frags in decomp_pairs:
        if not frags:
            frags = [smi]
        labels = [vocab.get(f, unk) for f in frags]
        n = len(labels)
        items.append({
            'smiles': smi,
            'fragments': frags,
            'node_labels': labels,
            'tree_tokens': labels,
            'tree_structure': {
                'node_labels': labels,
                'nodes': list(range(n)),
                'edges': [(i, i + 1) for i in range(n - 1)],
            },
        })
    return items


def frag_stats(decomp_pairs):
    nfrags, sizes = [], []
    from rdkit import Chem
    for smi, frags in decomp_pairs:
        if not frags:
            continue
        nfrags.append(len(frags))
        for f in frags:
            m = Chem.MolFromSmiles(f)
            if m:
                sizes.append(sum(1 for a in m.GetAtoms() if a.GetAtomicNum() != 0))
    import numpy as np
    return {
        'mean_frags_per_mol': float(np.mean(nfrags)) if nfrags else 0,
        'mean_frag_size': float(np.mean(sizes)) if sizes else 0,
        'n_mol': len(nfrags),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['fiedler', 'brics', 'jt'])
    ap.add_argument('--src_dir', default='data_full')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--max_atoms', type=int, default=12)
    ap.add_argument('--min_freq', type=int, default=2)
    ap.add_argument('--max_vocab', type=int, default=5000)
    ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='debug: cap molecules')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.src_dir, 'zinc_train.txt')) as f:
        train = [l.strip() for l in f if l.strip()]
    with open(os.path.join(args.src_dir, 'zinc_val.txt')) as f:
        val = [l.strip() for l in f if l.strip()]
    if args.limit:
        train, val = train[:args.limit], val[:max(1, args.limit // 10)]
    print(f"[{args.method}] train={len(train)} val={len(val)} nproc={args.nproc}", flush=True)

    t0 = time.time()
    print("Decomposing train ...", flush=True)
    dtrain = parallel_decompose(train, args.method, args.max_atoms, args.nproc)
    print("Decomposing val ...", flush=True)
    dval = parallel_decompose(val, args.method, args.max_atoms, args.nproc)
    print(f"Decomposition done in {time.time()-t0:.0f}s", flush=True)

    vocab, n_uniq, n_fail = build_vocab(dtrain, args.min_freq, args.max_vocab)
    with open(os.path.join(args.out_dir, 'vocab.json'), 'w') as f:
        json.dump(vocab, f)
    print(f"vocab={len(vocab)} unique_frags={n_uniq} decomp_fail={n_fail}", flush=True)

    train_items = to_items(dtrain, vocab)
    val_items = to_items(dval, vocab)
    torch.save(train_items, os.path.join(args.out_dir, 'train.pt'))
    torch.save(val_items, os.path.join(args.out_dir, 'val.pt'))

    stats = {
        'method': args.method,
        'vocab_size': len(vocab),
        'unique_fragments': n_uniq,
        'decomp_fail': n_fail,
        'train_stats': frag_stats(dtrain),
        'val_stats': frag_stats(dval),
        'n_train': len(train_items),
        'n_val': len(val_items),
    }
    with open(os.path.join(args.out_dir, 'prep_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    print("STATS:", json.dumps(stats), flush=True)
    print(f"Saved to {args.out_dir}", flush=True)


if __name__ == '__main__':
    main()
