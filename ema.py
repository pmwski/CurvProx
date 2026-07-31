import torch
from contextlib import contextmanager

class ParamEMA:

    """Bias-corrected exponential moving average of a parameter list.

    The average is held as a shadow copy and never participates in training.
    `applied()` temporarily swaps the averaged weights into the live model so an
    evaluation can be run against them, then restores the training weights.

    The shadow starts at zero (not at the current weights) so the bias correction
    1 / (1 - decay^t) is exact -- this matters for short runs, where an
    uncorrected EMA stays anchored to the random init for most of training.
    """

    def __init__(self, params, decay=0.99):

        if not (0.0 < decay < 1.0):

            raise ValueError('ema decay must be in (0, 1)')

        self.params = list(params)

        if not self.params:

            raise ValueError('ParamEMA needs at least one parameter')

        self.decay = float(decay)
        self.t = 0
        self.shadow = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def update(self):

        self.t += 1

        for s, p in zip(self.shadow, self.params):

            s.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    def averaged(self):

        if (self.t == 0):

            return [p.detach().clone() for p in self.params]

        bias = 1.0 - self.decay ** self.t

        return [s / bias for s in self.shadow]

    @contextmanager
    def applied(self):

        """Swap in the averaged weights for the duration of the block.

        Yields True if the swap happened, False if no update has been recorded
        yet (in which case the live weights are left untouched).
        """

        if (self.t == 0):

            yield False
            return

        backup = [p.detach().clone() for p in self.params]

        with torch.no_grad():

            for p, a in zip(self.params, self.averaged()):

                p.copy_(a)

        try:

            yield True

        finally:

            with torch.no_grad():

                for p, b in zip(self.params, backup):

                    p.copy_(b)

if __name__ == '__main__':

    torch.manual_seed(0)

    p = torch.nn.Parameter(torch.zeros(3))
    ema = ParamEMA([p], decay=0.9)
    history = []

    for step in range(1, 21):

        with torch.no_grad():

            p.add_(torch.ones(3))

        history.append(p.detach().clone())
        ema.update()

    # closed form: bias-corrected EMA is a normalized geometric average of history
    w = torch.tensor([0.9 ** (len(history) - 1 - i) for i in range(len(history))])
    w = w / w.sum()
    expected = sum((wi * h for wi, h in zip(w, history)))
    got = ema.averaged()[0]

    print(f'ema value      : {got.tolist()}')
    print(f'closed form    : {expected.tolist()}')
    print(f'max abs error  : {(got - expected).abs().max().item():.3e}')

    assert torch.allclose(got, expected, atol=1e-5), 'bias correction is wrong'

    live_before = p.detach().clone()

    with ema.applied() as ok:

        assert ok
        assert not torch.allclose(p.detach(), live_before), 'applied() did not swap'

    assert torch.allclose(p.detach(), live_before), 'applied() did not restore'

    print('bias correction exact; applied() swaps and restores')
