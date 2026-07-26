"""
exp_fcd_diag.py — FCD decomposition diagnostic.
Decompose+reassemble all ZINC val molecules with Fiedler-BFS v2, compute:
  FCD(original val vs train)  -> self-consistency baseline (~0)
  FCD(reassembled val vs train)
  dFCD = reassembled - original = decomposition+assembly contribution
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from fiedler_decomp_v2 import decompose_molecule, assemble_fragments
from metrics import compute_fcd, canonicalize
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


def load_smiles(path):
    with open(path) as f:
        return [l.strip().split()[0] for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--val', default='data/zinc_val.txt')
    ap.add_argument('--train', default='data/zinc_train.txt')
    ap.add_argument('--gen_fcd', type=float, default=14.41,
                    help='total generation FCD for the attribution split')
    ap.add_argument('--out', default='results_rebuttal/fcd_diagnostic.json')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    val = load_smiles(args.val)
    train = load_smiles(args.train)
    print(f'Val {len(val)} Train {len(train)}', flush=True)

    reassembled, n_fail, n_multi = [], 0, 0
    for i, smi in enumerate(val):
        if i % 5000 == 0:
            print(f'  {i}/{len(val)} fail={n_fail}', flush=True)
        frags = decompose_molecule(smi, max_atoms=12)
        if not frags:
            n_fail += 1; reassembled.append(smi); continue
        if len(frags) > 1:
            n_multi += 1
        reasm = assemble_fragments(frags)
        if reasm and Chem.MolFromSmiles(reasm):
            can = canonicalize(reasm)
            reassembled.append(can if can else smi)
        else:
            n_fail += 1; reassembled.append(smi)

    print(f'fail={n_fail} multi={n_multi}', flush=True)
    print('FCD reassembled vs train...', flush=True)
    fcd_re = compute_fcd(reassembled, train[:10000])
    print('FCD original vs train...', flush=True)
    fcd_or = compute_fcd(val[:len(reassembled)], train[:10000])

    res = {
        'n_val': len(val), 'n_fail': n_fail, 'n_multi_frag': n_multi,
        'fcd_original_val_vs_train': fcd_or,
        'fcd_reassembled_val_vs_train': fcd_re,
        'delta_fcd_decomp_assembly': (fcd_re - fcd_or) if (fcd_re and fcd_or) else None,
        'fcd_generated_v2_tau1': args.gen_fcd,
        'generative_contribution': (args.gen_fcd - fcd_re) if fcd_re else None,
    }
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)
    print('Saved', args.out, flush=True)


if __name__ == '__main__':
    main()
