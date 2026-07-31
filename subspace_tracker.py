import torch
import torch.nn as nn
import math
from hvp import grads_with_graph, hvp_from_grad

def _shapes(params):

    return [p.shape for p in params]

def _flatten_list(tensors):

    return torch.cat([t.reshape(-1) for t in tensors])

def _unflatten_to_shapes(flat, shapes):

    out, offset = ([], 0)

    for s in shapes:

        n = math.prod(s)
        out.append(flat[offset:offset + n].reshape(s))
        offset += n

    return out

def _flatten_basis(V):

    cols = [_flatten_list(vi) for vi in V]
    return torch.stack(cols, dim=1)

def _unflatten_basis(mat, shapes):

    k = mat.shape[1]
    return [_unflatten_to_shapes(mat[:, j], shapes) for j in range(k)]

def _qr_orthonormalize(V, shapes):

    M = _flatten_basis(V)
    Q, _ = torch.linalg.qr(M, mode='reduced')

    return _unflatten_basis(Q, shapes)

def _hvp_against(loss, params, v):

    g = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
    gv = sum(((gi * vi).sum() for gi, vi in zip(g, v)))
    Hv = torch.autograd.grad(gv, params, retain_graph=True)

    return [h.detach() for h in Hv]

def _avg_hv(loss_fn, batches, params, v, device):

    accum = [torch.zeros_like(p) for p in params]

    for batch in batches:

        loss = loss_fn(batch)
        Hv = _hvp_against(loss, params, v)

        for i, h in enumerate(Hv):

            accum[i] += h

        del loss, Hv

    return [a / len(batches) for a in accum]

def block_hessian_power_iter(loss_fn, batches, params, k, n_iter, device, init_V=None, progress=False):

    shapes = _shapes(params)

    if init_V is None:

        V = []

        for _ in range(k):

            V.append([torch.randn_like(p) for p in params])

        V = _qr_orthonormalize(V, shapes)

    else:

        V = init_V

    for it in range(n_iter):

        HV = [_avg_hv(loss_fn, batches, params, v, device) for v in V]
        V_raw = HV

        V = _qr_orthonormalize(V_raw, shapes)

        if progress:

            print(f'    block-power iter {it + 1}/{n_iter}', flush=True)

    lambdas = torch.zeros(k)

    for i, v in enumerate(V):

        Hv = _avg_hv(loss_fn, batches, params, v, device)
        lambdas[i] = sum(((h * vi).sum() for h, vi in zip(Hv, v)))

    return (V, lambdas)

def hutchinson_trace(loss_fn, batches, params, n_samples, device, rademacher=True):

    samples = []

    for _ in range(n_samples):

        if rademacher:

            z = [torch.randint(0, 2, p.shape, device=p.device).float().mul_(2).sub_(1) for p in params]

        else:

            z = [torch.randn_like(p) for p in params]

        Hz = _avg_hv(loss_fn, batches, params, z, device)
        zT_H_z = float(sum(((h * zi).sum() for h, zi in zip(Hz, z))))
        samples.append(zT_H_z)

    samples_t = torch.tensor(samples)
    return (float(samples_t.mean()), float(samples_t.std()))

class SubspaceTracker:

    def __init__(self, params, k, beta=0.95, n_power_iter=1):

        if (k < 1):

            raise ValueError('k must be >= 1')

        self.params = list(params)
        self.k = int(k)
        self.beta = float(beta)
        self.n_power_iter = int(n_power_iter)
        self.shapes = _shapes(self.params)
        raw = []

        for _ in range(self.k):

            raw.append([torch.randn_like(p).detach() for p in self.params])

        self.V = _qr_orthonormalize(raw, self.shapes)
        self.lambdas = torch.zeros(self.k)

    def update_from_grad(self, g):

        """Rotate the subspace and refresh the eigenvalues from one live graph.

        g must come from autograd.grad(loss, self.params, create_graph=True). All
        k directions and the k Rayleigh quotients reuse it, so the refresh costs
        no extra forward passes and every direction is measured against the same
        stochastic loss surface.
        """

        for _ in range(self.n_power_iter):

            HV = []

            for v in self.V:

                HV.append([h.detach() for h in hvp_from_grad(g, self.params, v)])

            mixed = []

            for v, hv in zip(self.V, HV):

                mixed.append([self.beta * vi + (1.0 - self.beta) * h for vi, h in zip(v, hv)])

            self.V = _qr_orthonormalize(mixed, self.shapes)

        new_lambdas = torch.zeros(self.k)

        for i, v in enumerate(self.V):

            Hv = hvp_from_grad(g, self.params, v)
            new_lambdas[i] = float(sum(((h * vi).sum() for h, vi in zip(Hv, v))))

        self.lambdas = new_lambdas

    def update(self, loss):

        self.update_from_grad(grads_with_graph(loss, self.params))

    def directions(self):

        return self.V

    def top_eigenvalues(self):

        return self.lambdas
