"""
Collect and format all experiment results into a comparison table (TKDE paper Table 1).
"""
import os
import json
import argparse
import glob


def load_eval(path):
    with open(path) as f:
        return json.load(f)


def fmt(v, decimals=4):
    if v is None:
        return '-'
    if isinstance(v, float):
        return f'{v:.{decimals}f}'
    return str(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval_dir', type=str, default='./eval_results')
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.eval_dir, '*_eval.json')))
    if not files:
        print(f"No eval files in {args.eval_dir}")
        return

    rows = []
    for fp in files:
        d = load_eval(fp)
        b = d.get('benchmark', {})
        props = b.get('properties', {})
        cond  = d.get('conditional', {}) or {}
        opt   = d.get('optimization', {}) or {}

        row = {
            'Run': d.get('run_name', os.path.basename(fp)),
            'Validity':   b.get('validity', None),
            'Uniq@1k':    b.get('uniqueness_1k', None),
            'Uniq@10k':   b.get('uniqueness_10k', None),
            'Novelty':    b.get('novelty', None),
            'FCD':        b.get('fcd', None),
            'QED':        props.get('qed', {}).get('mean', None),
            'LogP':       props.get('logp', {}).get('mean', None),
            'SA':         props.get('sa', {}).get('mean', None),
            'Lipinski':   props.get('lipinski_ratio', None),
            'Cond.QED':   cond.get('hit_rates', {}).get('qed', None),
            'Pareto%':    opt.get('pareto_hit_rate', None),
        }
        rows.append(row)

    # Print table
    cols = list(rows[0].keys())
    widths = [max(len(c), max(len(fmt(r[c])) for r in rows)) + 2 for c in cols]

    header = ''.join(c.ljust(w) for c, w in zip(cols, widths))
    sep    = '-' * sum(widths)
    print(sep)
    print('RESULTS TABLE — SpectralMol Ablation Study (TKDE)')
    print(sep)
    print(header)
    print(sep)
    for row in rows:
        line = ''.join(fmt(row[c]).ljust(w) for c, w in zip(cols, widths))
        print(line)
    print(sep)

    # Save as JSON
    out = os.path.join(args.eval_dir, 'summary_table.json')
    with open(out, 'w') as f:
        json.dump(rows, f, indent=2, default=str)
    print(f"\nSaved to {out}")


if __name__ == '__main__':
    main()
