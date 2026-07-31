import math
import torch
import torch.nn as nn
from contextlib import contextmanager

class LoRALinear(nn.Module):

    def __init__(self, base, r, alpha):

        super().__init__()

        if r <= 0:

            raise ValueError('LoRA rank r must be positive')
        
        self.frozen = base
        self.frozen.weight.requires_grad_(False)

        if self.frozen.bias is not None:

            self.frozen.bias.requires_grad_(False)

        self.r = r
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        in_features = base.in_features
        out_features = base.out_features
        self.A = nn.Parameter(torch.empty(in_features, r))
        self.B = nn.Parameter(torch.zeros(r, out_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def in_features(self):

        return self.frozen.in_features

    @property
    def out_features(self):

        return self.frozen.out_features

    def trainable_parameters(self):

        yield self.A
        yield self.B

    def forward(self, x):

        return self.frozen(x) + x @ self.A @ self.B * self.scaling

    def extra_repr(self):

        return f'r={self.r}, alpha={self.alpha}, scaling={self.scaling:.4f}'

def _get_parent(model, dotted_name):

    parts = dotted_name.split('.')
    parent = model

    for p in parts[:-1]:

        parent = getattr(parent, p)

    return (parent, parts[-1])

def inject_lora(model, target_names=('query', 'value'), r=8, alpha=16.0):

    targets = set(target_names)
    to_replace = []
    for name, module in model.named_modules():

        if not isinstance(module, nn.Linear):

            continue

        leaf = name.rsplit('.', 1)[-1]
        if leaf in targets:

            to_replace.append((name, module))

    lora_modules = []
    for name, linear in to_replace:

        parent, attr = _get_parent(model, name)
        lora = LoRALinear(linear, r=r, alpha=alpha)
        setattr(parent, attr, lora)
        lora_modules.append(lora)

    for p in model.parameters():

        p.requires_grad_(False)

    for lora in lora_modules:

        for p in lora.trainable_parameters():

            p.requires_grad_(True)

    return (model, lora_modules)

def lora_trainable_parameters(lora_modules):

    params = []

    for m in lora_modules:

        params.extend(m.trainable_parameters())

    return params

@contextmanager
def lora_scaled(lora_modules, gamma):

    """Temporarily rescale every LoRA contribution by gamma.

    This is the WiSE-FT interpolation for LoRA. Weight-space interpolation
    between the pretrained and fine-tuned model is

        W(gamma) = (1 - gamma) * W0 + gamma * (W0 + s A B) = W0 + gamma * s A B

    so for a frozen base the interpolation collapses exactly to scaling the LoRA
    branch -- no copy of the backbone is needed. gamma=0 recovers the pretrained
    backbone, gamma=1 the fine-tuned model, and gamma>1 extrapolates.

    Caveat: this only interpolates the adapter. The classifier head is trained
    from a random init and is left at its fine-tuned value, so gamma=0 is a
    linear probe on frozen features, NOT a zero-shot model as in the original
    WiSE-FT setting.
    """

    old = [m.scaling for m in lora_modules]

    for m in lora_modules:

        m.scaling = m.scaling * float(gamma)

    try:

        yield

    finally:

        for m, o in zip(lora_modules, old):

            m.scaling = o

def count_trainable_params(model):

    trainable = sum((p.numel() for p in model.parameters() if p.requires_grad))
    total = sum((p.numel() for p in model.parameters()))
    return (trainable, total)

if __name__ == '__main__':

    torch.manual_seed(0)

    class ToyBlock(nn.Module):

        def __init__(self, d=32):

            super().__init__()
            self.query = nn.Linear(d, d)
            self.key = nn.Linear(d, d)
            self.value = nn.Linear(d, d)
            self.out = nn.Linear(d, d)

        def forward(self, x):

            return self.out(self.query(x) + self.value(x) + self.key(x))

    class ToyModel(nn.Module):

        def __init__(self, n_layers=3, d=32):

            super().__init__()
            self.layers = nn.ModuleList([ToyBlock(d) for _ in range(n_layers)])

        def forward(self, x):

            for layer in self.layers:

                x = layer(x)

            return x

    model = ToyModel()
    before_trainable, before_total = count_trainable_params(model)
    model, lora_modules = inject_lora(model, target_names=('query', 'value'), r=4, alpha=8.0)
    after_trainable, after_total = count_trainable_params(model)

    print(f'injected {len(lora_modules)} LoRA layers')
    print(f'before injection: {before_trainable:,} trainable / {before_total:,} total')
    print(f'after  injection: {after_trainable:,} trainable / {after_total:,} total')
    print(f'trainable fraction: {after_trainable / after_total:.4%}')

    x = torch.randn(2, 5, 32)
    y = model(x)

    print(f'forward ok: input {tuple(x.shape)} -> output {tuple(y.shape)}')

    loss = y.pow(2).mean()
    loss.backward()
    grads_only_on_lora = all(((p.grad is not None) == p.requires_grad for p in model.parameters()))

    print(f'grads exist iff requires_grad: {grads_only_on_lora}')

    for name, p in model.named_parameters():

        if p.requires_grad:

            assert 'A' in name or 'B' in name, f'unexpected trainable param: {name}'

    print('only LoRA A/B params are trainable')
