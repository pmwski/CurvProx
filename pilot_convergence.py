import argparse
import csv
import time
import paths
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from curvature_filter import make_curvature_filter_step
from curvature_prox import make_curvature_prox_step
from ema import ParamEMA
from lora import lora_scaled, lora_trainable_parameters
from random_prox import make_random_prox_step
from regularizers import l2sp_penalty
from sam import make_plain_step, make_sam_step, vanilla_grad_direction

# data.py / model.py are imported inside main() rather than at module scope: they
# pull in transformers and datasets, and smoke_test.py drives run_method with a
# toy model so the training logic can be checked without those installed.

CSV_KEYS = ['method', 'step', 'wall_s', 'train_loss', 'val_loss', 'val_acc', 'ood_loss', 'ood_acc', 'lambda_hat', 'eval_kind', 'gamma', 'lam_raw', 'lam_pc']

def trainable_parameters(model):

    return [p for p in model.parameters() if p.requires_grad]

def quick_eval(model, loader, device, max_batches):

    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0

    with torch.no_grad():

        for i, batch in enumerate(loader):

            if (i >= max_batches):

                break

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = model(**batch)
            preds = out.logits.argmax(dim=-1)
            n = batch['labels'].size(0)
            correct += (preds == batch['labels']).sum().item()
            total += n
            loss_sum += out.loss.item() * n

    if was_training:

        model.train()

    return (loss_sum / max(total, 1), correct / max(total, 1))

def make_loss_fn(device, lora_modules=None, l2sp=0.0):

    """Training objective: task loss, plus an optional L2-SP pull toward the
    pretrained weights.

    The penalty is inside loss_fn deliberately, so the curvature trackers see the
    Hessian of the objective actually being optimized rather than of the task
    loss alone.
    """

    def loss_fn(model, batch):

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = model(**batch).loss

        if (l2sp != 0.0) and (lora_modules is not None):

            penalty = l2sp_penalty(lora_modules, l2sp)

            if penalty is not None:

                loss = loss + penalty

        return loss

    return loss_fn

def run_linear_probe(model, lora_modules, loss_fn, args, train_loader):

    """LP-FT phase 1: train the classifier head with the adapter frozen.

    Fine-tuning from a randomly initialized head drags the features around to
    accommodate it; warming the head up first is what LP-FT is buying. The
    adapter optimizer is built fresh afterwards, so no head-phase moments leak
    into the fine-tuning phase.
    """

    lora_params = lora_trainable_parameters(lora_modules)

    for p in lora_params:

        p.requires_grad_(False)

    head = [p for p in model.classifier.parameters()]

    for p in head:

        p.requires_grad_(True)

    lp_lr = args.lp_lr if args.lp_lr is not None else args.lr
    lp_args = argparse.Namespace(**vars(args))
    lp_args.lr = lp_lr
    lp_opt = build_optimizer(head, lp_args)
    lp_step = make_plain_step(loss_fn, lp_opt)
    model.train()
    done = 0
    last = float('nan')

    while (done < args.lp_steps):

        for batch in train_loader:

            if (done >= args.lp_steps):

                break

            last = lp_step(model, batch)
            done += 1

    for p in lora_params:

        p.requires_grad_(True)

    print(f'  linear probe: {done} steps, final head loss={last:.4f}')

    return last

def build_optimizer(params, args):

    """AdamW by default; SGD is what the proximal derivation actually assumes.

    The damping coefficient c = mu*lr*lam / (1 + mu*lr*lam) solves

        argmin_d  g.d + (1/2lr)||d||^2 + (mu*lam/2)(v.d)^2

    whose (1/2lr)||d||^2 trust region is the SGD one. Under AdamW the update is
    preconditioned by P = diag(1/(sqrt(v_hat)+eps)), and the same problem in that
    metric puts the correction along P v with coefficient carrying v.P v -- so
    applying the Euclidean formula to Adam leaves an uncontrolled residual along
    v even at c = 1. Running SGD makes the existing math exactly correct, which
    separates "curvature damping does not help" from "Adam undid the damping".
    """

    if (args.optimizer == 'sgd'):

        return torch.optim.SGD(params, lr=args.lr, momentum=args.sgd_momentum, weight_decay=args.weight_decay)

    return torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

def run_method(method, args, train_loader, val_loader, ood_loader, device, build_fn):

    torch.manual_seed(args.seed)
    model, lora_modules, _ = build_fn()
    model.to(device)
    loss_fn = make_loss_fn(device, lora_modules, args.l2sp)

    if (args.lp_steps > 0):

        run_linear_probe(model, lora_modules, loss_fn, args, train_loader)

    optimizer = build_optimizer(trainable_parameters(model), args)
    curv_state = None

    if (method == 'lora'):

        step_fn = make_plain_step(loss_fn, optimizer)

    elif (method == 'sam'):

        step_fn = make_sam_step(loss_fn, optimizer, args.rho, vanilla_grad_direction, needs_grad_at_w=True)

    elif (method == 'curvature_prox'):

        step_fn, _, curv_state = make_curvature_prox_step(loss_fn, optimizer, lora_modules, mu=args.curv_mu, curv_refresh=args.curv_refresh, curv_power_iter=args.curv_power_iters, curv_beta=args.curv_beta, skip_tracker=False, fixed_prox_c=args.fixed_prox_c, curv_batches=args.curv_batches, track_all=args.curv_track_all)

    elif (method == 'curvature_filter'):

        step_fn, _, curv_state = make_curvature_filter_step(loss_fn, optimizer, lora_modules, k=args.curv_k, mu=args.curv_mu, curv_refresh=args.curv_refresh, curv_power_iter=args.curv_power_iters, curv_beta=args.curv_beta)

    elif (method == 'random_prox'):

        step_fn, curv_state = make_random_prox_step(loss_fn, optimizer, lora_modules, mu=args.curv_mu, refresh=args.curv_refresh, fixed_prox_c=args.fixed_prox_c, track_all=args.curv_track_all)

    else:

        raise ValueError(f'unsupported method: {method}')

    ema = None

    if (args.ema_decay > 0.0):

        ema = ParamEMA(trainable_parameters(model), decay=args.ema_decay)

    def row_for(step_val, wall, train_loss_val, kind, gamma, vloss, vacc, oloss, oacc):

        return {'method': method, 'step': step_val, 'wall_s': wall, 'train_loss': train_loss_val, 'val_loss': vloss, 'val_acc': vacc, 'ood_loss': oloss, 'ood_acc': oacc, 'lambda_hat': curv_state['lambda_hat'] if curv_state is not None else float('nan'), 'eval_kind': kind, 'gamma': gamma, 'lam_raw': float('nan'), 'lam_pc': float('nan')}

    def evaluate():

        vloss, vacc = quick_eval(model, val_loader, device, args.val_batches)
        oloss, oacc = quick_eval(model, ood_loader, device, args.ood_batches)

        return (vloss, vacc, oloss, oacc)

    def probe(step_val, wall, train_loss_val):

        rows = []
        vloss, vacc, oloss, oacc = evaluate()
        rows.append(row_for(step_val, wall, train_loss_val, 'raw', 1.0, vloss, vacc, oloss, oacc))

        if ema is not None:

            with ema.applied() as swapped:

                if swapped:

                    evl, eva, eol, eoa = evaluate()
                    rows.append(row_for(step_val, wall, train_loss_val, 'ema', 1.0, evl, eva, eol, eoa))

        return (rows, vacc, oacc)

    def wise_sweep(step_val, wall):

        rows = []

        for gamma in args.wise_gammas:

            with lora_scaled(lora_modules, gamma):

                vloss, vacc, oloss, oacc = evaluate()

            rows.append(row_for(step_val, wall, float('nan'), 'wise', gamma, vloss, vacc, oloss, oacc))

            print(f'    wise gamma={gamma:.2f}  val_acc={vacc:.4f}  ood_acc={oacc:.4f}')

            if ema is not None:

                with ema.applied() as swapped:

                    if swapped:

                        with lora_scaled(lora_modules, gamma):

                            vloss, vacc, oloss, oacc = evaluate()

                        rows.append(row_for(step_val, wall, float('nan'), 'ema_wise', gamma, vloss, vacc, oloss, oacc))

        return rows

    results = []
    t0 = time.time()
    step = 0
    model.train()
    init_rows, vacc, oacc = probe(0, 0.0, float('nan'))
    results.extend(init_rows)

    print(f'  {method} step {0:4d}  train_loss=    -    val_acc={vacc:.4f}  ood_acc={oacc:.4f}  (init)')

    train_loss = float('nan')

    while (step < args.max_steps):

        for batch in train_loader:

            if (step >= args.max_steps):

                break

            train_loss = step_fn(model, batch)
            step += 1

            if ema is not None:

                ema.update()

            if (step % args.eval_every == 0) or (step == args.max_steps):

                wall = time.time() - t0
                rows, vacc, oacc = probe(step, wall, train_loss)
                results.extend(rows)

                print(f'  {method} step {step:4d}  train_loss={train_loss:.4f}  val_acc={vacc:.4f}  ood_acc={oacc:.4f}  ({wall:.0f}s)')

    if args.wise_gammas:

        results.extend(wise_sweep(step, time.time() - t0))

    if (args.final_ood_batches > 0):

        # one big probe at the end: a 1024-example OOD set resolves ~0.001, which
        # is smaller than the effects being chased, so the small per-step probes
        # are for the curve and this is the number to report
        oloss, oacc = quick_eval(model, ood_loader, device, args.final_ood_batches)
        vloss, vacc = quick_eval(model, val_loader, device, args.val_batches)
        results.append(row_for(step, time.time() - t0, float('nan'), 'final', 1.0, vloss, vacc, oloss, oacc))

        print(f'  FINAL big eval ({args.final_ood_batches * args.batch_size} ood examples): val_acc={vacc:.4f}  ood_acc={oacc:.4f}')

    if (args.measure_sharpness > 0):

        from eos_probe import adam_precond_sqrt, top_sharpness

        probe = []

        for b in train_loader:

            probe.append(b)

            if (len(probe) >= args.measure_sharpness):

                break

        tp = trainable_parameters(model)
        lam_raw = top_sharpness(loss_fn, model, probe, tp, args.power_iters_final, 0.0)
        sqrtP = adam_precond_sqrt(optimizer, tp)
        lam_pc = top_sharpness(loss_fn, model, probe, tp, args.power_iters_final, 0.0, sqrtP=sqrtP) if sqrtP is not None else float('nan')
        row = row_for(step, time.time() - t0, float('nan'), 'sharpness', 1.0, float('nan'), float('nan'), float('nan'), float('nan'))
        row['lam_raw'] = lam_raw
        row['lam_pc'] = lam_pc
        results.append(row)

        print(f'  FINAL sharpness: lam_max(H)={lam_raw:.2f}  lam_max(P^1/2 H P^1/2)={lam_pc:.1f}')

    return results

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', default='lora', help='comma-separated subset of {lora, sam, curvature_prox, curvature_filter, random_prox}')
    parser.add_argument('--max_steps', type=int, default=1500)
    parser.add_argument('--eval_every', type=int, default=50)
    parser.add_argument('--val_batches', type=int, default=8)
    parser.add_argument('--ood_batches', type=int, default=12)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--rho', type=float, default=0.05, help='SAM radius')
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=float, default=16.0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model_name', default='bert-base-uncased')
    parser.add_argument('--tokenizer_name', default=None, help='defaults to --model_name; set to bert-base-uncased for the small BERT checkpoints, which reuse that vocab but ship no fast tokenizer')
    parser.add_argument('--curv_refresh', type=int, default=10, help='curvature_prox: refresh tracker every N steps')
    parser.add_argument('--curv_power_iters', type=int, default=1, help='curvature_prox: power-iter steps per refresh')
    parser.add_argument('--curv_beta', type=float, default=0.9, help='curvature_prox: EMA factor for tracker')
    parser.add_argument('--curv_mu', type=float, default=1.0, help='curvature_prox/curvature_filter: damping strength')
    parser.add_argument('--curv_track_all', action='store_true', help='track and damp over ALL trainable params, not just the LoRA block: the classifier head is ~1.5%% of params but carries ~56%% of the top eigenvector')
    parser.add_argument('--measure_sharpness', type=int, default=0, help='batches used for a final lambda_max measurement (raw and Adam-preconditioned); 0 disables')
    parser.add_argument('--final_ood_batches', type=int, default=0, help='run one large OOD eval at the last step; 0 disables')
    parser.add_argument('--curv_batches', type=int, default=1, help='curvature_prox: average the HVP over this many recent batches per refresh; single-batch top eigenvectors only agree ~0.8-0.9 with each other')
    parser.add_argument('--curv_k', type=int, default=4, help='curvature_filter: number of tracked directions')
    parser.add_argument('--fixed_prox_c', type=float, default=None, help='Override the curvature-scaled damping with a FIXED coefficient (curvature_prox and random_prox). Clamped to [0, 0.95].')
    parser.add_argument('--optimizer', default='adamw', choices=['adamw', 'sgd'], help="sgd is the metric the proximal derivation of c assumes; adamw's preconditioner leaves a residual along v even at c=1")
    parser.add_argument('--sgd_momentum', type=float, default=0.9, help='momentum for --optimizer sgd')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='decoupled weight decay on the trainable (adapter + head) params')
    parser.add_argument('--l2sp', type=float, default=0.0, help='L2-SP coefficient: penalize ||W - W_pretrained||^2, i.e. the LoRA delta s*A@B')
    parser.add_argument('--ema_decay', type=float, default=0.0, help='EMA decay over adapter+head weights; 0 disables. Logged as extra eval_kind=ema rows.')
    parser.add_argument('--lp_steps', type=int, default=0, help='LP-FT: train the classifier head alone for this many steps before fine-tuning')
    parser.add_argument('--lp_lr', type=float, default=None, help='LP-FT: learning rate for the head-only phase (defaults to --lr)')
    parser.add_argument('--wise_gammas', default='', help='WiSE-FT: comma-separated interpolation coefficients evaluated at the final step, e.g. 0,0.25,0.5,0.75,1')
    parser.add_argument('--power_iters_final', type=int, default=100, help='power iterations for the final sharpness measurement')
    parser.add_argument('--out_csv', default='pilot_convergence.csv')
    args = parser.parse_args()
    args.wise_gammas = [float(g) for g in args.wise_gammas.split(',') if g.strip()] if args.wise_gammas else []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'device: {device}')

    from data import get_amazon_ood, get_sst2
    from model import build_model

    def build_fn():

        return build_model(num_labels=2, model_name=args.model_name, lora_r=args.lora_r, lora_alpha=args.lora_alpha, tokenizer_name=args.tokenizer_name)

    _, _, tokenizer = build_fn()
    train_loader, val_loader = get_sst2(tokenizer, args.batch_size, args.max_len)
    ood_loader = get_amazon_ood(tokenizer, args.batch_size, args.max_len, n_samples=max(2000, args.ood_batches * args.batch_size))

    print(f'val examples per eval : {args.val_batches * args.batch_size}')
    print(f'ood examples per eval : {args.ood_batches * args.batch_size}')
    print(f'steps per method : {args.max_steps}')
    print(f'eval cadence : every {args.eval_every} steps')
    print(f'methods : {args.methods}')
    print(f'lr={args.lr} weight_decay={args.weight_decay} l2sp={args.l2sp} ema_decay={args.ema_decay} lp_steps={args.lp_steps} wise={args.wise_gammas}')

    all_results = []

    for method in args.methods.split(','):

        print(f'\n=== {method} ===')
        all_results.extend(run_method(method, args, train_loader, val_loader, ood_loader, device, build_fn))

    with open(args.out_csv, 'w', newline='') as f:

        writer = csv.DictWriter(f, fieldnames=CSV_KEYS)
        writer.writeheader()

        for r in all_results:

            writer.writerow(r)
    print(f'\nwrote {args.out_csv}')

if __name__ == '__main__':

    main()
