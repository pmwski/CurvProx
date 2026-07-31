import argparse
import paths
import torch
from curvature_prox import make_curvature_prox_step
from hvp import grads_with_graph, hvp_from_grad

"""Is EigenvectorTracker actually tracking the top eigenvector?

The tracker mixes v <- normalize(beta*v + (1-beta)*Hv) with beta=0.9 and runs one
power iteration per refresh. Because Hv enters UNNORMALIZED, the pull toward the
eigenvector scales with ||Hv|| ~ lambda; when curvature is small relative to
beta, v barely rotates and can stay near its random initialization for most of
training.

This script measures that directly against a converged reference: on the same
batch, run many plain power iterations (v <- Hv/||Hv||) from a random start and
compare. All iterations reuse a single forward pass, so the reference is cheap.

Reported per probe:
  cos(v_track, v_ref)   1.0 means the tracker found the top eigendirection
  rayleigh ratio        R(v_track)/R(v_ref); 1.0 means it captures the curvature
  cos(v_track, v_init)  1.0 means the tracker never moved off its random init
  cos(v_rand, v_ref)    the chance baseline, ~0 in high dimension
"""

def _flat(vs):

    return torch.cat([v.reshape(-1) for v in vs])

def _cos(a, b):

    fa, fb = (_flat(a), _flat(b))

    return float((fa @ fb) / (fa.norm() * fb.norm()).clamp_min(1e-12))

def _normalize(vs):

    n = _flat(vs).norm().clamp_min(1e-12)

    return [v / n for v in vs]

def _rayleigh(g, params, v):

    Hv = hvp_from_grad(g, params, v, retain_graph=True)

    return float(sum(((h * vi).sum() for h, vi in zip(Hv, v))))

def reference_top_eigvec(loss_fn, model, batch, params, n_iter, shift):

    """Converged top eigenvector by plain power iteration on one retained graph.

    A positive shift makes the operator (H + shift*I) so the iteration converges
    to the algebraically largest eigenvalue rather than the largest in magnitude
    -- without it a large negative eigenvalue would win the race.
    """

    loss = loss_fn(model, batch)
    g = grads_with_graph(loss, params)
    v = _normalize([torch.randn_like(p) for p in params])

    for _ in range(n_iter):

        Hv = hvp_from_grad(g, params, v, retain_graph=True)
        shifted = [h + shift * vi for h, vi in zip(Hv, v)]
        v = _normalize([s.detach() for s in shifted])

    return (v, _rayleigh(g, params, v), g)

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', default='prajjwal1/bert-small')
    parser.add_argument('--tokenizer_name', default='bert-base-uncased')
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--probe_every', type=int, default=50)
    parser.add_argument('--ref_iters', type=int, default=100)
    parser.add_argument('--shift', type=float, default=200.0)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--curv_refresh', type=int, default=10)
    parser.add_argument('--curv_beta', type=float, default=0.9)
    parser.add_argument('--curv_power_iters', type=int, default=1)
    parser.add_argument('--curv_batches', type=int, default=1)
    args = parser.parse_args()

    from data import get_sst2
    from model import build_model

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    model, lora_modules, tokenizer = build_model(num_labels=2, model_name=args.model_name, tokenizer_name=args.tokenizer_name)
    model.to(device)
    train_loader, _ = get_sst2(tokenizer, args.batch_size, args.max_len)

    lora_params = []

    for m in lora_modules:

        lora_params.extend(m.trainable_parameters())

    def loss_fn(m, batch):

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        return m(**batch).loss

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    step_fn, tracker, state = make_curvature_prox_step(loss_fn, optimizer, lora_modules, curv_refresh=args.curv_refresh, curv_beta=args.curv_beta, curv_power_iter=args.curv_power_iters, curv_batches=args.curv_batches)

    v_init = [v.clone() for v in tracker.v]
    model.train()

    print(f'device={device}  beta={args.curv_beta}  refresh={args.curv_refresh}  power_iters={args.curv_power_iters}')
    print(f'reference: {args.ref_iters} plain power iterations, shift={args.shift}')
    print(f'\n{"step":>5} {"cos(track,ref)":>15} {"R_track/R_ref":>14} {"lam_track":>10} {"lam_ref":>10} {"cos(track,init)":>16} {"cos(rand,ref)":>14}')

    step = 0
    prev_v = [v.clone() for v in tracker.v]

    while (step < args.steps):

        for batch in train_loader:

            if (step >= args.steps):

                break

            if (step % args.probe_every == 0):

                v_track = [v.clone() for v in tracker.v]
                v_ref, lam_ref, g = reference_top_eigvec(loss_fn, model, batch, lora_params, args.ref_iters, args.shift)
                lam_track = _rayleigh(g, lora_params, v_track)
                v_rand = _normalize([torch.randn_like(p) for p in lora_params])
                ratio = lam_track / lam_ref if abs(lam_ref) > 1e-12 else float('nan')

                print(f'{step:>5} {abs(_cos(v_track, v_ref)):>15.4f} {ratio:>14.4f} {lam_track:>10.3f} {lam_ref:>10.3f} {abs(_cos(v_track, v_init)):>16.4f} {abs(_cos(v_rand, v_ref)):>14.4f}', flush=True)

                del g

            step_fn(model, batch)
            step += 1

            if (step % args.curv_refresh == 0):

                prev_v = [v.clone() for v in tracker.v]

    print('\ninterpretation:')
    print('  cos(track,ref) near 1  -> tracker found the top eigendirection')
    print('  cos(track,init) near 1 -> tracker never left its random initialization')
    print('  cos(rand,ref) is the chance level for this dimensionality')

if __name__ == '__main__':

    main()
