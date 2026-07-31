import torch
import torch.nn as nn
from collections import deque
from lora import LoRALinear
from hvp import assign_grads, grads_with_graph, index_subset, optimizer_params, rayleigh_from_grad
from tracker import EigenvectorTracker

def _rayleigh(loss, params, v):

    g = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
    gv = sum(((gi * vi).sum() for gi, vi in zip(g, v)))
    Hv = torch.autograd.grad(gv, params, retain_graph=False)

    return float(sum(((h * vi).sum().item() for h, vi in zip(Hv, v))))

def make_curvature_prox_step(loss_fn, optimizer, lora_modules, mu=1.0, curv_refresh=10, curv_power_iter=1, curv_beta=0.9, skip_tracker=False, fixed_prox_c=None, fused=True, curv_batches=1, track_all=False):

    """Damp the gradient along the top Hessian eigendirection of the LoRA block.

    fused=True computes the update gradient, the eigenvector rotation and the
    Rayleigh quotient from a SINGLE forward pass. The unfused path calls loss_fn
    three separate times on a refresh step, which is 3x the cost and -- because
    dropout resamples per forward -- measures v and lambda_hat on different
    stochastic loss surfaces than the gradient being corrected. fused=False is
    kept only so the two can be compared.
    """

    lora_params = []

    for m in lora_modules:

        lora_params.extend(m.trainable_parameters())

    if not lora_params:

        raise ValueError('curvature_prox needs at least one LoRA parameter')

    all_params = optimizer_params(optimizer)

    # The classifier head is ~1.5% of trainable parameters but carries ~56% of
    # the top eigenvector's energy, so tracking the LoRA block alone damps only
    # part of the sharpest direction. track_all extends the tracker, the Rayleigh
    # quotient and the correction over every trainable parameter.
    track_params = all_params if track_all else lora_params
    lora_idx = index_subset(all_params, track_params)
    tracker = None

    if not skip_tracker:

        tracker = EigenvectorTracker(track_params, beta=curv_beta, n_power_iter=curv_power_iter)

    n_curv_batches = max(1, int(curv_batches))
    recent = deque(maxlen=max(0, n_curv_batches - 1))
    state = {'step': 0, 'lambda_hat': 0.0, 'vTg': 0.0, 'coef': 0.0}

    def refresh_fused(model, batch):

        """Refresh the direction, then populate .grad from the current batch.

        With curv_batches > 1 the Hessian-vector products are averaged over the
        current batch plus the most recent ones, which sharpens the direction:
        single-minibatch top eigenvectors agree with each other only ~0.8-0.9, so
        the estimate is sampling-limited, not iteration-limited.

        Only the CURVATURE estimate is averaged. The gradient that reaches the
        optimizer still comes from this step's batch alone, so the training
        signal is untouched.
        """

        loss = loss_fn(model, batch)
        g_all = grads_with_graph(loss, all_params)
        g_lora = [g_all[i] for i in lora_idx]
        gs = [g_lora]

        for past in recent:

            gs.append(grads_with_graph(loss_fn(model, past), track_params))

        tracker.update_from_grads(gs)
        lams = [rayleigh_from_grad(g, track_params, tracker.v, retain_graph=(i + 1 < len(gs))) for i, g in enumerate(gs)]
        state['lambda_hat'] = max(sum(lams) / len(lams), 0.0)
        assign_grads(all_params, g_all)

        return loss.item()

    def refresh_unfused(model, batch):

        loss = loss_fn(model, batch)
        loss.backward()
        tracker.update(loss_fn(model, batch))
        lam = _rayleigh(loss_fn(model, batch), track_params, tracker.v)
        state['lambda_hat'] = max(lam, 0.0)

        return loss.item()

    def step(model, batch):

        optimizer.zero_grad()
        do_refresh = (not skip_tracker) and (state['step'] % curv_refresh == 0)

        if do_refresh:

            loss_val = refresh_fused(model, batch) if fused else refresh_unfused(model, batch)

        else:

            loss = loss_fn(model, batch)
            loss.backward()
            loss_val = loss.item()

        # buffered AFTER the refresh so the current batch is never counted twice
        if (recent.maxlen or 0) > 0:

            recent.append(batch)

        if skip_tracker:

            optimizer.step()
            state['step'] += 1
            return loss_val

        lr = float(optimizer.param_groups[0]['lr'])
        lam_hat = state['lambda_hat']

        # c interpolates the update between plain SGD and the Dom/Bulk extremes
        # of Zakarin & Singh (arXiv:2505.11972): c=0 is SGD, c=1 projects the
        # gradient entirely OUT of the dominant subspace (Bulk-SGD), and c<0
        # amplifies along it instead (toward Dom-SGD). Negative c is the half the
        # old [0, 0.95] clamp excluded.
        if fixed_prox_c is not None:

            coef = max(-2.0, min(float(fixed_prox_c), 0.95))

        else:

            # a negative mu selects the Dom side; taking |mu| inside the rule
            # keeps the denominator away from the 1 + mu*lr*lam = 0 singularity
            mu_abs = abs(mu)
            sign = 1.0 if (mu >= 0) else -1.0
            coef = sign * mu_abs * lr * lam_hat / (1.0 + mu_abs * lr * lam_hat)

        state['coef'] = coef
        v = tracker.v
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
        return loss_val

    return (step, tracker, state)
