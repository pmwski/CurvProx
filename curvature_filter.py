import torch
import torch.nn as nn
from lora import LoRALinear
from hvp import assign_grads, grads_with_graph, index_subset, optimizer_params
from subspace_tracker import SubspaceTracker, _hvp_against

def make_curvature_filter_step(loss_fn, optimizer, lora_modules, k=4, mu=1.0, curv_refresh=10, curv_power_iter=1, curv_beta=0.9, fused=True):

    """Damp the gradient inside the top-k Hessian eigensubspace of the LoRA block.

    See make_curvature_prox_step for what fused=True buys.
    """

    lora_params = []

    for m in lora_modules:

        lora_params.extend(m.trainable_parameters())

    if not lora_params:

        raise ValueError('curvature_filter needs at least one LoRA parameter')

    tracker = SubspaceTracker(lora_params, k=k, beta=curv_beta, n_power_iter=curv_power_iter)
    all_params = optimizer_params(optimizer)
    lora_idx = index_subset(all_params, lora_params)
    state = {'step': 0, 'lambdas': torch.zeros(k), 'coefs': torch.zeros(k), 'vTg': torch.zeros(k), 'lambda_max': 0.0, 'lambda_hat': 0.0}

    def step(model, batch):

        optimizer.zero_grad()
        do_refresh = (state['step'] % curv_refresh == 0)

        if do_refresh and fused:

            loss = loss_fn(model, batch)
            g_all = grads_with_graph(loss, all_params)
            tracker.update_from_grad([g_all[i] for i in lora_idx])
            state['lambdas'] = tracker.lambdas.clamp(min=0.0)
            assign_grads(all_params, g_all)

        else:

            loss = loss_fn(model, batch)
            loss.backward()

            if do_refresh:

                tracker.update(loss_fn(model, batch))
                state['lambdas'] = tracker.lambdas.clamp(min=0.0)

        lr = float(optimizer.param_groups[0]['lr'])
        lambdas = state['lambdas']
        coefs = mu * lr * lambdas / (1.0 + mu * lr * lambdas)
        state['coefs'] = coefs
        state['lambda_max'] = float(lambdas.max()) if k > 0 else 0.0
        state['lambda_hat'] = state['lambda_max']
        vTg = torch.zeros(k)
        V = tracker.V

        for i, v in enumerate(V):

            s = 0.0

            for p, vi in zip(lora_params, v):

                if p.grad is not None:
                    
                    s += float((vi * p.grad).sum().item())

            vTg[i] = s

        state['vTg'] = vTg

        with torch.no_grad():

            for i, v in enumerate(V):

                c = float(coefs[i])
                vTg_i = float(vTg[i])

                if (c == 0.0) or (vTg_i == 0.0):
                    
                    continue

                scale = c * vTg_i

                for p, vi in zip(lora_params, v):

                    if p.grad is not None:

                        p.grad.add_(vi, alpha=-scale)

        optimizer.step()
        state['step'] += 1
        return loss.item()

    return (step, tracker, state)
