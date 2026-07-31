import torch
import torch.nn as nn
from lora import LoRALinear
from hvp import grads_with_graph, hvp_from_grad

def _normalize_list(vs):

    sq = sum((t.detach().pow(2).sum() for t in vs))
    norm = sq.sqrt().clamp_min(1e-12)

    return [t / norm for t in vs]

class EigenvectorTracker:

    def __init__(self, params, beta=0.95, n_power_iter=1):

        self.params = list(params)

        if not self.params:

            raise ValueError('EigenvectorTracker needs at least one parameter')

        self.beta = float(beta)
        self.n_power_iter = int(n_power_iter)
        v0 = [torch.randn_like(p) for p in self.params]
        self.v = [t.detach() for t in _normalize_list(v0)]

    def update_from_grads(self, gs):

        """Rotate v using one or more already-built differentiable gradients.

        Each g must come from autograd.grad(loss, self.params, create_graph=True)
        on a graph that is still alive; power iterations reuse them, so a refresh
        costs no additional forward passes beyond the ones already taken.

        Passing several gradients averages Hv over their batches. That matters:
        at batch size 32 the top eigenvector of one minibatch Hessian agrees with
        another's only ~0.8-0.9, so a single-batch estimate is direction-limited
        by sampling noise rather than by the power iteration.
        """

        if not gs:

            raise ValueError('update_from_grads needs at least one gradient')

        for _ in range(self.n_power_iter):

            accum = None

            for g in gs:

                Hv = hvp_from_grad(g, self.params, self.v)

                if accum is None:

                    accum = [h.detach().clone() for h in Hv]

                else:

                    for a, h in zip(accum, Hv):

                        a.add_(h.detach())

            Hv_avg = [a / len(gs) for a in accum]
            mixed = [self.beta * vi + (1.0 - self.beta) * hv for vi, hv in zip(self.v, Hv_avg)]
            self.v = [t.detach() for t in _normalize_list(mixed)]

    def update_from_grad(self, g):

        self.update_from_grads([g])

    def update(self, loss):

        self.update_from_grad(grads_with_graph(loss, self.params))

    def direction(self):
        
        return self.v

class MultiTracker:

    def __init__(self, lora_modules, beta=0.95, n_power_iter=1):

        self.modules = list(lora_modules)
        self.trackers = []
        self._param_lookup = {}

        for module in self.modules:

            params = list(module.trainable_parameters())
            tracker = EigenvectorTracker(params, beta=beta, n_power_iter=n_power_iter)
            idx = len(self.trackers)
            self.trackers.append(tracker)

            for slot, p in enumerate(params):

                self._param_lookup[id(p)] = (idx, slot)

    def update_all(self, loss):

        for tracker in self.trackers:

            tracker.update(loss)

    def direction_for(self, param):

        entry = self._param_lookup.get(id(param))

        if entry is None:

            return None

        idx, slot = entry
        return self.trackers[idx].v[slot]