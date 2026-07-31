import argparse
import paths
import torch
from curvature_prox import make_curvature_prox_step
from hvp import grads_with_graph, hvp_from_grad
from random_prox import make_random_prox_step
from sam import make_plain_step

"""Edge-of-stability probe: does curvature damping act as a per-direction LR?

Damping the gradient along v by a factor c shrinks the effective step along that
direction to lr*(1-c), which raises the stability threshold there from 2/lr to
2/(lr*(1-c)). At the edge of stability sharpness rises until it meets the
threshold and then hovers, so the prediction is that curvature damping ends
SHARPER than the undamped baseline -- the opposite of the flatness motivation --
by roughly a factor 1/(1-c).

Two sharpness measures are reported, both over ALL trainable parameters (the
LoRA blocks AND the classifier head; the tracker used during training sees only
the LoRA block, which is why it cannot test this):

  lambda_max(H)                   raw sharpness; the 2/lr threshold is for GD
  lambda_max(P^1/2 H P^1/2)       preconditioned sharpness, the quantity that
                                  matters under Adam, where P = 1/(sqrt(v_hat)+eps)
"""

def _flat(vs):

    return torch.cat([v.reshape(-1) for v in vs])

def _normalize(vs):

    n = _flat(vs).norm().clamp_min(1e-12)

    return [v / n for v in vs]

def adam_precond_sqrt(optimizer, params):

    """sqrt(P) for AdamW, or None if the optimizer has no second moment yet."""

    out = []

    for p in params:

        st = optimizer.state.get(p, {})

        if 'exp_avg_sq' not in st:

            return None

        step = float(st.get('step', 1))
        beta2 = optimizer.param_groups[0]['betas'][1]
        bias2 = 1.0 - beta2 ** max(step, 1.0)
        eps = optimizer.param_groups[0]['eps']
        denom = (st['exp_avg_sq'] / bias2).sqrt() + eps
        out.append((1.0 / denom).sqrt())

    return out

def top_sharpness(loss_fn, model, batches, params, n_iter, shift, sqrtP=None):

    """Largest eigenvalue via power iteration, Hv averaged over several batches.

    shift=0 gives plain power iteration, which converges to the largest-MAGNITUDE
    eigenvalue -- standard for sharpness measurement, and equal to lambda_max
    whenever the top positive eigenvalue dominates |lambda_min|, as it does near
    a minimum. A positive shift would target the algebraically largest instead,
    but only converges if it is small relative to the spectrum gap.

    With sqrtP supplied the operator becomes P^1/2 H P^1/2, the one Adam sees.
    """

    gs = [grads_with_graph(loss_fn(model, b), params) for b in batches]
    v = _normalize([torch.randn_like(p) for p in params])

    def op(vec):

        u = [a * b for a, b in zip(sqrtP, vec)] if sqrtP is not None else vec
        accum = None

        for g in gs:

            Hu = hvp_from_grad(g, params, u, retain_graph=True)

            if accum is None:

                accum = [h.detach().clone() for h in Hu]

            else:

                for a, h in zip(accum, Hu):

                    a.add_(h.detach())

        accum = [a / len(gs) for a in accum]

        return [a * b for a, b in zip(sqrtP, accum)] if sqrtP is not None else accum

    for _ in range(n_iter):

        Hv = op(v)
        v = _normalize([h + shift * vi for h, vi in zip(Hv, v)])

    Hv = op(v)

    return float(sum(((h * vi).sum() for h, vi in zip(Hv, v))))

def run(cfg, args, train_loader, device, build_fn, loss_fn_factory):

    torch.manual_seed(cfg['seed'])
    model, lora_modules, _ = build_fn()
    model.to(device)
    loss_fn = loss_fn_factory(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg['lr'], weight_decay=0.01)

    if (cfg['method'] == 'lora'):

        step_fn = make_plain_step(loss_fn, optimizer)

    elif (cfg['method'] == 'curvature_prox'):

        step_fn, _, _ = make_curvature_prox_step(loss_fn, optimizer, lora_modules, fixed_prox_c=cfg['c'], curv_refresh=args.curv_refresh, track_all=cfg.get('track_all', False))

    else:

        step_fn, _ = make_random_prox_step(loss_fn, optimizer, lora_modules, fixed_prox_c=cfg['c'], refresh=args.curv_refresh, track_all=cfg.get('track_all', False))

    model.train()
    step = 0
    probe_batches = None
    trace = []

    while (step < args.steps):

        for batch in train_loader:

            if (step >= args.steps):

                break

            if probe_batches is None:

                probe_batches = [batch]

            elif len(probe_batches) < args.probe_batches:

                probe_batches.append(batch)

            step_fn(model, batch)
            step += 1

            if (step % args.probe_every == 0) or (step == args.steps):

                lam = top_sharpness(loss_fn, model, probe_batches, trainable, args.power_iters, args.shift)
                trace.append((step, lam))

    sqrtP = adam_precond_sqrt(optimizer, trainable)
    lam_raw = trace[-1][1]
    lam_pc = top_sharpness(loss_fn, model, probe_batches, trainable, args.power_iters, args.shift_pc, sqrtP=sqrtP) if sqrtP is not None else float('nan')

    return {'trace': trace, 'lam_raw': lam_raw, 'lam_pc': lam_pc}

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', default='prajjwal1/bert-small')
    parser.add_argument('--tokenizer_name', default='bert-base-uncased')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--probe_every', type=int, default=250)
    parser.add_argument('--probe_batches', type=int, default=4)
    parser.add_argument('--power_iters', type=int, default=100)
    parser.add_argument('--shift', type=float, default=0.0)
    parser.add_argument('--shift_pc', type=float, default=0.0)
    parser.add_argument('--curv_refresh', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--seeds', default='0,1')
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]

    from data import get_sst2
    from model import build_model

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def build_fn():

        return build_model(num_labels=2, model_name=args.model_name, tokenizer_name=args.tokenizer_name)

    def loss_fn_factory(dev):

        def loss_fn(m, batch):

            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}

            return m(**batch).loss

        return loss_fn

    _, _, tokenizer = build_fn()
    train_loader, _ = get_sst2(tokenizer, args.batch_size, args.max_len)

    configs = [{'tag': 'lora', 'method': 'lora', 'c': None, 'lr': 5e-4}]
    configs += [{'tag': f'curvprox_LORA_c{c:g}', 'method': 'curvature_prox', 'c': c, 'lr': 5e-4} for c in (0.20, 0.50)]
    configs += [{'tag': f'curvprox_ALL_c{c:g}', 'method': 'curvature_prox', 'c': c, 'lr': 5e-4, 'track_all': True} for c in (0.20, 0.50)]
    configs += [{'tag': 'randprox_ALL_c0.5', 'method': 'random_prox', 'c': 0.50, 'lr': 5e-4, 'track_all': True}]

    print(f'device={device}  steps={args.steps}  power_iters={args.power_iters}  probe_batches={args.probe_batches}')
    print(f'\n{"config":<18}{"lr":>8}{"2/lr":>10}{"lam_max(H)":>12}{"lam/(2/lr)":>12}{"lam_precond":>14}   trace')

    for cfg in configs:

        lams = []
        pcs = []
        traces = []

        for seed in seeds:

            c = dict(cfg)
            c['seed'] = seed
            out = run(c, args, train_loader, device, build_fn, loss_fn_factory)
            lams.append(out['lam_raw'])
            pcs.append(out['lam_pc'])
            traces.append(out['trace'])

        lam = sum(lams) / len(lams)
        pc = sum(pcs) / len(pcs)
        thr = 2.0 / cfg['lr']
        tr = ' '.join(f'{l:.0f}' for _, l in traces[0])

        print(f"{cfg['tag']:<18}{cfg['lr']:>8.0e}{thr:>10.0f}{lam:>12.1f}{lam / thr:>12.3f}{pc:>14.1f}   {tr}", flush=True)

if __name__ == '__main__':

    main()
