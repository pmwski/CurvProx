import torch
import torch.nn as nn

def _global_norm(tensors):

    sq = sum((t.detach().pow(2).sum() for t in tensors))
    return sq.sqrt().clamp_min(1e-12)

def vanilla_grad_direction(params, grads, loss):

    norm = _global_norm(grads)
    return [g.detach() / norm for g in grads]

def random_direction(params, grads, loss):

    vs = [torch.randn_like(p) for p in params]
    norm = _global_norm(vs)

    return [v / norm for v in vs]

def make_plain_step(loss_fn, optimizer):

    def step(model, batch):

        optimizer.zero_grad()
        loss = loss_fn(model, batch)
        loss.backward()
        optimizer.step()

        return loss.item()

    return step

def make_sam_step(loss_fn, optimizer, rho, direction_fn, post_perturb_fn=None, needs_grad_at_w=True):

    def step(model, batch):

        trainable = [p for p in model.parameters() if p.requires_grad]
        loss = loss_fn(model, batch)

        if needs_grad_at_w:

            grads = list(torch.autograd.grad(loss, trainable, retain_graph=False))

        else:

            grads = [None] * len(trainable)

        direction = direction_fn(trainable, grads, loss)
        saved_eps = []

        with torch.no_grad():

            for p, d in zip(trainable, direction):

                eps = rho * d
                p.add_(eps)

                saved_eps.append(eps)
                
        optimizer.zero_grad()
        loss2 = loss_fn(model, batch)

        if post_perturb_fn is not None:

            post_perturb_fn(trainable, loss2)

        loss2.backward()

        with torch.no_grad():

            for p, eps in zip(trainable, saved_eps):

                p.sub_(eps)

        optimizer.step()
        optimizer.zero_grad()

        return loss.item()

    return step
