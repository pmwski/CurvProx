import argparse
import os
import subprocess
import sys
import time

"""Config grids for the curvature_prox vs lora vs sam comparison.

Each run is a separate `python pilot_convergence.py ...` process writing one CSV
into --out_dir; analyze.py aggregates them. Runs are independent, so an
interrupted sweep can be resumed -- existing CSVs are skipped unless --overwrite.
"""

def cfg(tag, **flags):

    return {'tag': tag, 'flags': flags}

def preset_sam_rho(args):

    """Tune SAM's radius before comparing against it.

    A single default rho is the weakest possible SAM baseline: rho is the one
    hyperparameter SAM has, and its best value is dataset- and scale-dependent.
    """

    return [cfg(f'sam_rho{rho:g}', methods='sam', rho=rho) for rho in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)]

def preset_reg(args):

    """Cheap regularizers that must be ruled out before crediting curvature.

    If plain LoRA with a tuned learning rate, weight decay, L2-SP, weight EMA or
    an LP-FT warmup closes the OOD gap, then curvature damping is not what is
    doing the work.
    """

    # EMA and WiSE-FT are evaluation-time only -- the EMA shadow never feeds back
    # into training and gamma-scaling happens after the last step -- so applying
    # them to every arm adds `ema`/`wise` rows without perturbing any trajectory.
    common = {'ema_decay': args.ema_decay, 'wise_gammas': args.wise_gammas}

    out = [cfg('lora_base', methods='lora', **common)]
    out += [cfg(f'lora_lr{lr:g}', methods='lora', lr=lr, **common) for lr in (1e-4, 2e-4)]
    out += [cfg(f'lora_wd{wd:g}', methods='lora', weight_decay=wd, **common) for wd in (0.0, 0.1, 0.5)]
    out += [cfg(f'lora_l2sp{c:g}', methods='lora', l2sp=c, **common) for c in (0.001, 0.01, 0.1)]
    out += [cfg(f'lora_lpft{n:d}', methods='lora', lp_steps=n, **common) for n in (100, 300)]

    # lora_base already carries the common decay, so only the alternative is new
    alt = {k: v for k, v in common.items() if k != 'ema_decay'}
    out += [cfg('lora_ema0.99', methods='lora', ema_decay=0.99, **alt)]

    return out

def preset_stack(args):

    """Does curvature damping add anything ON TOP of a well-regularized baseline?

    `main` compares curvature damping against bare LoRA, which only answers
    whether it helps at all. If a cheap regularizer already captures the same
    gain, the interesting question is whether the two compose or overlap -- so
    every arm here is run with the same regularizer bundle, and random_prox is
    carried along as the direction control at matched damping.
    """

    common = {'ema_decay': args.ema_decay, 'wise_gammas': args.wise_gammas}
    methods = [('lora', {'methods': 'lora'}), ('sam', {'methods': 'sam', 'rho': args.best_rho}), ('curvprox', {'methods': 'curvature_prox', 'fixed_prox_c': args.stack_c}), ('randprox', {'methods': 'random_prox', 'fixed_prox_c': args.stack_c})]
    bundles = [('l2sp', {'l2sp': args.stack_l2sp}), ('lpft', {'lp_steps': args.stack_lp_steps})]
    out = []

    for mname, mflags in methods:

        for bname, bflags in bundles:

            out.append(cfg(f'stack_{mname}_{bname}', **mflags, **bflags, **common))

    return out

def preset_main(args):

    """The headline comparison, with every arm sharing the same eval protocol.

    random_prox is the control that isolates the *direction*: same damping
    strength, random direction instead of the top eigenvector.
    """

    common = {'ema_decay': args.ema_decay, 'wise_gammas': args.wise_gammas}
    out = [cfg('main_lora', methods='lora', **common), cfg('main_sam', methods='sam', rho=args.best_rho, **common)]
    out += [cfg(f'main_curvprox_c{c:g}', methods='curvature_prox', fixed_prox_c=c, **common) for c in args.prox_cs]
    out += [cfg(f'main_randprox_c{c:g}', methods='random_prox', fixed_prox_c=c, **common) for c in args.prox_cs]
    out += [cfg('main_curvprox_auto', methods='curvature_prox', **common)]
    out += [cfg('main_curvfilter', methods='curvature_filter', **common)]

    return out

def preset_auto(args):

    """Active curvature tracking: let c follow lambda_hat instead of pinning it.

    main already runs the auto rule at the default mu=1, where the logged
    lambda_hat (~25-80) puts c around 0.02 -- below the fixed grid's floor of
    0.05, so the fixed arms do not bracket it. This preset sweeps mu to move the
    auto coefficient into the range the fixed arms cover, and adds the matching
    low fixed c so auto can be read against a pinned equivalent.

    random_prox carries the same rule as a control. Note it is matched in RULE,
    not in c: a random direction's Rayleigh quotient estimates the mean
    eigenvalue rather than the top one, so the same mu yields a smaller c. The
    fixed-c arms are what provide the matched-magnitude comparison.
    """

    common = {'ema_decay': args.ema_decay, 'wise_gammas': args.wise_gammas}
    out = []

    for mu in args.auto_mus:

        out.append(cfg(f'auto_curvprox_mu{mu:g}', methods='curvature_prox', curv_mu=mu, **common))
        out.append(cfg(f'auto_randprox_mu{mu:g}', methods='random_prox', curv_mu=mu, **common))

    for c in args.auto_low_cs:

        out.append(cfg(f'auto_curvprox_c{c:g}', methods='curvature_prox', fixed_prox_c=c, **common))
        out.append(cfg(f'auto_randprox_c{c:g}', methods='random_prox', fixed_prox_c=c, **common))

    return out

def preset_sgd_lr(args):

    """Retune the learning rate for SGD before comparing anything under it.

    lr=5e-4 was chosen for AdamW, whose preconditioner effectively rescales each
    coordinate; plain SGD at that rate barely moves the adapter. Comparing
    curvature damping under an untuned SGD would produce a flat null for a
    trivial reason, so pick lr on val_acc first.

    weight_decay is forced to 0 here: AdamW's decay is decoupled while SGD folds
    it into the gradient, so holding the number fixed across optimizers would
    silently change the regularization strength along with the learning rate.
    """

    return [cfg(f'sgdlr_lora_lr{lr:g}', methods='lora', optimizer='sgd', lr=lr, weight_decay=0.0) for lr in args.sgd_lrs]

def preset_sgd_main(args):

    """The decisive test: curvature damping under the metric its math assumes.

    c = mu*lr*lam/(1+mu*lr*lam) is the exact solution of a proximal problem with
    a Euclidean trust region, so under SGD the update really is orthogonal to v
    at c=1. If damping helps here but not under AdamW, the null result was the
    preconditioner. If it is null under both, it is a genuine negative.
    """

    common = {'optimizer': 'sgd', 'lr': args.sgd_lr, 'weight_decay': 0.0, 'ema_decay': args.ema_decay, 'wise_gammas': args.wise_gammas}
    out = [cfg('sgd_lora', methods='lora', **common)]
    out += [cfg(f'sgd_curvprox_c{c:g}', methods='curvature_prox', fixed_prox_c=c, **common) for c in args.prox_cs]
    out += [cfg(f'sgd_randprox_c{c:g}', methods='random_prox', fixed_prox_c=c, **common) for c in args.prox_cs]
    out += [cfg('sgd_curvprox_auto', methods='curvature_prox', **common)]
    out += [cfg('sgd_randprox_auto', methods='random_prox', **common)]

    return out

PRESETS = {'sam_rho': preset_sam_rho, 'reg': preset_reg, 'main': preset_main, 'stack': preset_stack, 'auto': preset_auto, 'sgd_lr': preset_sgd_lr, 'sgd_main': preset_sgd_main}

def build_command(config, seed, args, out_csv):

    cmd = [sys.executable, 'pilot_convergence.py', '--seed', str(seed), '--max_steps', str(args.max_steps), '--eval_every', str(args.eval_every), '--model_name', args.model_name, '--batch_size', str(args.batch_size), '--val_batches', str(args.val_batches), '--ood_batches', str(args.ood_batches), '--out_csv', out_csv]

    if args.tokenizer_name:

        cmd.extend(['--tokenizer_name', args.tokenizer_name])

    for key, value in config['flags'].items():

        if (value is None) or (value == '') or (value == []):

            continue

        if isinstance(value, (list, tuple)):

            value = ','.join((str(v) for v in value))

        cmd.extend([f'--{key}', str(value)])

    return cmd

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', default='main', choices=sorted(PRESETS.keys()))
    parser.add_argument('--out_dir', default='runs')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--max_steps', type=int, default=1500)
    parser.add_argument('--eval_every', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--val_batches', type=int, default=8)
    parser.add_argument('--ood_batches', type=int, default=12)
    parser.add_argument('--model_name', default='bert-base-uncased')
    parser.add_argument('--tokenizer_name', default=None)
    parser.add_argument('--best_rho', type=float, default=0.05, help='main preset: SAM radius, set from the sam_rho sweep')
    parser.add_argument('--prox_cs', default='0.05,0.10,0.20', help='main preset: fixed damping coefficients to compare')
    parser.add_argument('--stack_c', type=float, default=0.10, help='stack preset: damping coefficient, set from the main sweep')
    parser.add_argument('--stack_l2sp', type=float, default=0.01, help='stack preset: L2-SP coefficient, set from the reg sweep')
    parser.add_argument('--stack_lp_steps', type=int, default=200, help='stack preset: LP-FT head-only steps, set from the reg sweep')
    parser.add_argument('--auto_mus', default='10,100', help='auto preset: damping strengths for the curvature-scaled rule (mu=1 is already in main)')
    parser.add_argument('--auto_low_cs', default='0.02', help='auto preset: fixed coefficients matching where the auto rule actually lands')
    parser.add_argument('--sgd_lrs', default='1e-3,1e-2,1e-1,1.0', help='sgd_lr preset: learning rates to try for SGD')
    parser.add_argument('--sgd_lr', type=float, default=1e-2, help='sgd_main preset: SGD learning rate, set from the sgd_lr sweep')
    parser.add_argument('--ema_decay', type=float, default=0.999, help='main preset: applied to every arm, so it cannot confound the comparison')
    parser.add_argument('--wise_gammas', default='0,0.25,0.5,0.75,1.0')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    args.prox_cs = [float(c) for c in args.prox_cs.split(',') if c.strip()]
    args.auto_mus = [float(m) for m in args.auto_mus.split(',') if m.strip()]
    args.auto_low_cs = [float(c) for c in args.auto_low_cs.split(',') if c.strip()]
    args.sgd_lrs = [float(lr) for lr in args.sgd_lrs.split(',') if lr.strip()]
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    configs = PRESETS[args.preset](args)

    os.makedirs(args.out_dir, exist_ok=True)

    jobs = []

    for config in configs:

        for seed in seeds:

            out_csv = os.path.join(args.out_dir, f"{config['tag']}_seed{seed}.csv")
            jobs.append((config, seed, out_csv))

    print(f'preset      : {args.preset}')
    print(f'configs     : {len(configs)}')
    print(f'seeds       : {seeds}')
    print(f'total runs  : {len(jobs)}')
    print(f'out_dir     : {args.out_dir}')

    if args.dry_run:

        for config, seed, out_csv in jobs:

            print('  ' + ' '.join(build_command(config, seed, args, out_csv)))

        return

    t0 = time.time()
    done = 0
    skipped = 0
    failed = []

    for config, seed, out_csv in jobs:

        if os.path.exists(out_csv) and not args.overwrite:

            skipped += 1
            continue

        cmd = build_command(config, seed, args, out_csv)

        print(f"\n[{done + skipped + 1}/{len(jobs)}] {config['tag']} seed={seed}", flush=True)

        result = subprocess.run(cmd)

        if (result.returncode != 0):

            failed.append((config['tag'], seed))

            print(f"  FAILED (exit {result.returncode})", flush=True)

        done += 1

    print(f'\nfinished {done} runs ({skipped} skipped) in {time.time() - t0:.0f}s')

    if failed:

        print(f'FAILED runs: {failed}')

    print(f'now run: python analyze.py --run_dir {args.out_dir}')

if __name__ == '__main__':

    main()
