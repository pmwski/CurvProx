import torch
import torch.nn as nn
from lora import LoRALinear
from hvp import assign_grads, grads_with_graph, index_subset, optimizer_params, rayleigh_from_grad

def _random_unit_direction(params):

    v = [torch.randn_like(p).detach() for p in params]
    sq = sum((t.pow(2).sum() for t in v))
    norm = sq.sqrt().clamp_min(1e-12)

    return [t / norm for t in v]

def _rayleigh(loss, params, v):

    g = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
    gv = sum(((gi * vi).sum() for gi, vi in zip(g, v)))
    Hv = torch.autograd.grad(gv, params, retain_graph=False)

    return float(sum(((h * vi).sum().item() for h, vi in zip(Hv, v))))

def make_random_prox_step(loss_fn, optimizer, lora_modules, mu=1.0, refresh=10, fixed_prox_c=None, fused=True, track_all=False):

    """Control for curvature_prox: identical damping along a random direction.

    See make_curvature_prox_step for what fused=True buys -- here it folds the
    Rayleigh-quotient forward into the update forward, so a refresh step costs
    one forward instead of two.
    """

    lora_params = []

    for m in lora_modules:

        lora_params.extend(m.trainable_parameters())

    if not lora_params:

        raise ValueError('random_prox needs at least one LoRA parameter')

    all_params = optimizer_params(optimizer)
    track_params = all_params if track_all else lora_params
    lora_idx = index_subset(all_params, track_params)
    state = {'step': 0, 'lambda_hat': 0.0, 'vTg': 0.0, 'coef': 0.0, 'v': _random_unit_direction(track_params)}

    def step(model, batch):

        optimizer.zero_grad()
        do_refresh = (state['step'] % refresh == 0)

        if do_refresh and fused:

            state['v'] = _random_unit_direction(track_params)
            loss = loss_fn(model, batch)
            g_all = grads_with_graph(loss, all_params)
            g_lora = [g_all[i] for i in lora_idx]
            lam = rayleigh_from_grad(g_lora, track_params, state['v'], retain_graph=False)
            state['lambda_hat'] = max(lam, 0.0)
            assign_grads(all_params, g_all)

        else:

            loss = loss_fn(model, batch)
            loss.backward()

            if do_refresh:

                state['v'] = _random_unit_direction(track_params)
                lam = _rayleigh(loss_fn(model, batch), track_params, state['v'])
                state['lambda_hat'] = max(lam, 0.0)

        lr = float(optimizer.param_groups[0]['lr'])
        lam_hat = state['lambda_hat']

        if fixed_prox_c is not None:

            coef = max(-2.0, min(float(fixed_prox_c), 0.95))

        else:

            mu_abs = abs(mu)
            sign = 1.0 if (mu >= 0) else -1.0
            coef = sign * mu_abs * lr * lam_hat / (1.0 + mu_abs * lr * lam_hat)

        state['coef'] = coef
        v = state['v']
        vTg = 0.0

        for p, vi in zip(track_params, v):

            if p.grad is not None:

                vTg += float((vi * p.grad).sum().item())

        state['vTg'] = vTg

        if (coef != 0.0) and (vTg != 0.0):

            scale = coef * vTg

            with torch.no_grad():

                for p, vi in zip(track_params, v):

                    if p.grad is not None:

                        p.grad.add_(vi, alpha=-scale)

        optimizer.step()
        state['step'] += 1
        return loss.item()

    return (step, state)
