"""
exp_vocab_polarity.py  (fragment-vocabulary polarity analysis)
=======================================
WHY does the frequency-ranked fragment vocabulary bias generation toward low LogP,
and does a QED-weighted vocabulary help?

(1) Diagnose polarity bias: for the frequency-ranked top-5000 vocab vs the full
    fragment set, compare fragment-level LogP / heteroatom-fraction distributions.
    Hypothesis: frequent fragments are small polar linkers (low LogP), so a
    frequency-ranked vocab over-represents polar chemistry.
(2) Remedy test (decomposition-level, no retraining): build a QED-weighted vocab
    ranked by freq(f) * QED_proxy(f) and a LogP-balanced vocab, and measure the
    mean fragment LogP they would present to the model. This shows whether the
    remedy shifts the vocabulary's polarity, motivating the proposed fix.

CPU-only.
"""
import os, sys, json, argparse
from collections import Counter
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from fiedler_decomp_v2 import decompose_molecule


def frag_props(frag_smi):
    m = Chem.MolFromSmiles(frag_smi)
    if m is None:
        return None
    heavy = [a for a in m.GetAtoms() if a.GetAtomicNum() != 0]
    if not heavy:
        return None
    hetero = sum(1 for a in heavy if a.GetAtomicNum() not in (6,))
    try:
        logp = Crippen.MolLogP(m)
    except Exception:
        logp = 0.0
    return {'logp': logp, 'hetero_frac': hetero / len(heavy), 'n_heavy': len(heavy)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data_full/zinc_train.txt')
    ap.add_argument('--limit', type=int, default=50000)
    ap.add_argument('--max_vocab', type=int, default=5000)
    ap.add_argument('--out', default='results_rebuttal/vocab_polarity.json')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    with open(args.src) as f:
        smis = [l.strip().split()[0] for l in f if l.strip()][:args.limit]

    counter = Counter()
    for i, smi in enumerate(smis):
        if i % 10000 == 0:
            print(f'  {i}/{len(smis)}', flush=True)
        fr = decompose_molecule(smi, max_atoms=12)
        if fr:
            counter.update(fr)

    # props per unique fragment (cache)
    props = {}
    for f in counter:
        p = frag_props(f)
        if p:
            props[f] = p
    frags = [f for f in counter if f in props]

    def weighted_logp(rank_key, topk):
        ranked = sorted(frags, key=rank_key, reverse=True)[:topk]
        lps = [props[f]['logp'] for f in ranked]
        het = [props[f]['hetero_frac'] for f in ranked]
        sz = [props[f]['n_heavy'] for f in ranked]
        return {'mean_logp': float(np.mean(lps)), 'mean_hetero_frac': float(np.mean(het)),
                'mean_size': float(np.mean(sz)), 'n': len(ranked)}

    freq = lambda f: counter[f]
    # QED proxy for a fragment: use RDKit QED of the fragment with dummies stripped
    def qedw(f):
        m = Chem.MolFromSmiles(f.replace('*', '[H]'))
        try:
            q = QED.qed(m) if m else 0.3
        except Exception:
            q = 0.3
        return counter[f] * q
    # LogP-balance: prefer fragments near ZINC mean logp (~2.5) among frequent ones
    logp_bal = lambda f: counter[f] * np.exp(-abs(props[f]['logp'] - 0.5))  # per-fragment target ~0.5 (frags are small)

    result = {
        'n_unique_fragments': len(counter),
        'full_set_mean_logp': float(np.mean([props[f]['logp'] for f in frags])),
        'frequency_ranked_top5000': weighted_logp(freq, args.max_vocab),
        'qed_weighted_top5000': weighted_logp(qedw, args.max_vocab),
        'logp_balanced_top5000': weighted_logp(logp_bal, args.max_vocab),
        # bias evidence: most frequent fragments are small polar
        'top50_frequent_mean_logp': weighted_logp(freq, 50)['mean_logp'],
        'top50_frequent_mean_hetero': weighted_logp(freq, 50)['mean_hetero_frac'],
    }
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print('Saved', args.out, flush=True)


if __name__ == '__main__':
    main()
