import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict

"""Aggregate sweep CSVs into a comparison table.

Reports the FINAL-step value rather than the best-over-training value by default.
Best-over-training silently uses the OOD set for model selection, which inflates
every arm and inflates noisy arms most -- use --select best only to quantify that
gap, not to make claims.
"""

def parse_tag(path):

    name = os.path.basename(path)
    name = re.sub(r'\.csv$', '', name)
    m = re.match(r'^(.*)_seed(\d+)$', name)

    if m:

        return (m.group(1), int(m.group(2)))

    return (name, 0)

def load_rows(path):

    with open(path, newline='') as f:

        return list(csv.DictReader(f))

def to_float(x):

    try:

        return float(x)

    except (TypeError, ValueError):

        return float('nan')

def mean_std(xs):

    xs = [x for x in xs if x == x]

    if not xs:

        return (float('nan'), float('nan'))

    m = sum(xs) / len(xs)

    if (len(xs) < 2):

        return (m, 0.0)

    var = sum(((x - m) ** 2 for x in xs)) / (len(xs) - 1)

    return (m, math.sqrt(var))

def collect(run_dir, select, eval_kind):

    """-> {(tag, method, eval_kind, gamma): {seed: (val_acc, ood_acc, step, wall)}}"""

    out = defaultdict(dict)

    for path in sorted(glob.glob(os.path.join(run_dir, '*.csv'))):

        tag, seed = parse_tag(path)
        by_arm = defaultdict(list)

        for r in load_rows(path):

            kind = r.get('eval_kind', 'raw') or 'raw'
            gamma = to_float(r.get('gamma', 1.0))
            by_arm[(r['method'], kind, gamma)].append(r)

        for (method, kind, gamma), rows in by_arm.items():

            if (eval_kind != 'all') and (kind != eval_kind):

                continue

            rows = [r for r in rows if to_float(r['ood_acc']) == to_float(r['ood_acc'])]

            if not rows:

                continue

            if (select == 'best') and (kind in ('raw', 'ema')):

                pick = max(rows, key=lambda r: to_float(r['ood_acc']))

            else:

                pick = max(rows, key=lambda r: to_float(r['step']))

            out[(tag, method, kind, gamma)][seed] = (to_float(pick['val_acc']), to_float(pick['ood_acc']), to_float(pick['step']), to_float(pick['wall_s']))

    return out

def format_table(agg, sort_by):

    rows = []

    for (tag, method, kind, gamma), per_seed in agg.items():

        vals = list(per_seed.values())
        v_m, v_s = mean_std([v[0] for v in vals])
        o_m, o_s = mean_std([v[1] for v in vals])
        w_m, _ = mean_std([v[3] for v in vals])
        rows.append({'tag': tag, 'method': method, 'kind': kind, 'gamma': gamma, 'n': len(vals), 'val': v_m, 'val_sd': v_s, 'ood': o_m, 'ood_sd': o_s, 'wall': w_m})

    key = (lambda r: -r['ood']) if (sort_by == 'ood') else (lambda r: -r['val'])
    rows.sort(key=key)

    width = max([len(r['tag']) for r in rows] + [6])
    header = f"{'config'.ljust(width)}  {'kind':<8} {'gamma':>5}  {'n':>2}  {'val_acc':>15}  {'ood_acc':>15}  {'wall_s':>8}"

    lines = [header, '-' * len(header)]

    for r in rows:

        val = f"{r['val']:.4f} +/- {r['val_sd']:.4f}"
        ood = f"{r['ood']:.4f} +/- {r['ood_sd']:.4f}"
        lines.append(f"{r['tag'].ljust(width)}  {r['kind']:<8} {r['gamma']:>5.2f}  {r['n']:>2}  {val:>15}  {ood:>15}  {r['wall']:>8.0f}")

    return ('\n'.join(lines), rows)

def paired_delta(agg, baseline_tag, target_tag, kind='raw'):

    """Per-seed OOD difference target - baseline.

    Paired across seeds, because seed variance on a 384-example OOD probe is
    large compared to the effects being chased here.
    """

    base = {k: v for k, v in agg.items() if (k[0] == baseline_tag) and (k[2] == kind)}
    targ = {k: v for k, v in agg.items() if (k[0] == target_tag) and (k[2] == kind)}

    if not base or not targ:

        return None

    b = list(base.values())[0]
    t = list(targ.values())[0]
    shared = sorted(set(b.keys()) & set(t.keys()))

    if not shared:

        return None

    deltas = [t[s][1] - b[s][1] for s in shared]
    m, sd = mean_std(deltas)

    return {'n': len(shared), 'mean': m, 'sd': sd, 'sem': sd / math.sqrt(len(shared)) if len(shared) > 1 else 0.0, 'deltas': deltas}

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', default='runs')
    parser.add_argument('--select', default='final', choices=['final', 'best'], help="'best' selects the step with the highest OOD acc, which is OOD model selection -- reporting only")
    parser.add_argument('--eval_kind', default='all', choices=['all', 'raw', 'ema', 'wise', 'ema_wise', 'final', 'sharpness'], help="'final' selects the large end-of-training OOD eval, which is the number to report; 'raw' is the small per-step probe")
    parser.add_argument('--sort_by', default='ood', choices=['ood', 'val'])
    parser.add_argument('--baseline', default=None, help='tag to compute paired per-seed deltas against, e.g. main_lora')
    args = parser.parse_args()

    agg = collect(args.run_dir, args.select, args.eval_kind)

    if not agg:

        print(f'no CSVs found in {args.run_dir}')
        return

    table, rows = format_table(agg, args.sort_by)

    print(f'run_dir={args.run_dir}  select={args.select}  eval_kind={args.eval_kind}\n')
    print(table)

    if args.baseline:

        print(f'\npaired OOD deltas vs {args.baseline} (raw, per-seed):\n')
        tags = sorted({r['tag'] for r in rows})

        for tag in tags:

            if (tag == args.baseline):

                continue

            d = paired_delta(agg, args.baseline, tag)

            if d is None:

                continue

            flag = '' if abs(d['mean']) > 2 * d['sem'] else '   (within 2 SEM of zero)'

            print(f"  {tag:<28} {d['mean']:+.4f} +/- {d['sem']:.4f} SEM  (n={d['n']}){flag}")

if __name__ == '__main__':

    main()
