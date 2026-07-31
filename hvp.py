import torch

"""Hessian-vector products that reuse a single forward pass.

The straightforward way to write a curvature step is to call loss_fn once per
thing you need (the update gradient, the eigenvector rotation, the Rayleigh
quotient). That costs one forward each, and -- because dropout resamples on
every forward -- each of those quantities is taken from a *different* stochastic
loss surface. Building one graph with create_graph=True and reusing it for every
HVP fixes both problems at once.
"""

def grads_with_graph(loss, params):

    """First derivatives that are themselves differentiable (for later HVPs).

    allow_unused mirrors loss.backward(), which leaves .grad untouched for a
    parameter the loss does not depend on rather than raising.
    """

    return torch.autograd.grad(loss, params, create_graph=True, retain_graph=True, allow_unused=True)

def hvp_from_grad(g, params, v, retain_graph=True):

    """H @ v, where g is a create_graph=True gradient over the same params.

    Results follow the order of `params`; a component whose parameter received no
    gradient contributes nothing and comes back as zeros.
    """

    terms = [(gi * vi).sum() for gi, vi in zip(g, v) if gi is not None]

    if not terms:

        return [torch.zeros_like(p) for p in params]

    Hv = torch.autograd.grad(sum(terms), params, retain_graph=retain_graph, allow_unused=True)

    return [h if h is not None else torch.zeros_like(p) for h, p in zip(Hv, params)]

def rayleigh_from_grad(g, params, v, retain_graph=True):

    """v^T H v, reusing an existing graph."""

    Hv = hvp_from_grad(g, params, v, retain_graph=retain_graph)

    return float(sum(((h * vi).sum().item() for h, vi in zip(Hv, v))))

def assign_grads(params, grads):

    """Write detached first derivatives into .grad, as loss.backward() would."""

    with torch.no_grad():

        for p, g in zip(params, grads):

            if g is None:

                continue

            gd = g.detach()

            if p.grad is None:

                p.grad = gd.clone()

            else:

                p.grad.copy_(gd)

def index_subset(params, subset):

    """Positions of `subset` within `params`, matched by identity."""

    pos = {id(p): i for i, p in enumerate(params)}
    idx = []

    for p in subset:

        if id(p) not in pos:

            raise ValueError('subset parameter is not in the optimizer param list')

        idx.append(pos[id(p)])

    return idx

def optimizer_params(optimizer):

    out = []

    for group in optimizer.param_groups:

        out.extend(group['params'])

    return out

if __name__ == '__main__':

    torch.manual_seed(0)

    # quadratic with a known Hessian: f(x) = 0.5 x^T A x, H = A (symmetrized)
    n = 6
    M = torch.randn(n, n)
    A = M + M.transpose(0, 1)
    x = torch.nn.Parameter(torch.randn(n))
    loss = 0.5 * (x @ A @ x)
    v = torch.randn(n)
    v = v / v.norm()

    g = grads_with_graph(loss, [x])
    Hv = hvp_from_grad(g, [x], [v])[0]
    lam = rayleigh_from_grad(g, [x], [v], retain_graph=False)

    print(f'||Hv - Av||     : {(Hv - A @ v).abs().max().item():.3e}')
    print(f'rayleigh vs vAv : {abs(lam - float(v @ A @ v)):.3e}')

    assert torch.allclose(Hv, A @ v, atol=1e-4), 'HVP does not match the true Hessian'
    assert abs(lam - float(v @ A @ v)) < 1e-4, 'Rayleigh quotient is wrong'

    assign_grads([x], g)

    assert torch.allclose(x.grad, A @ x.detach(), atol=1e-4), 'assign_grads mismatch'

    print('HVP, Rayleigh quotient and assign_grads all match closed form')
