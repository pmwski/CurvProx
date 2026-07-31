import argparse
import copy
import paths
import torch
import torch.nn as nn
import torch.nn.functional as F
from lora import inject_lora, lora_scaled, lora_trainable_parameters
from pilot_convergence import CSV_KEYS, run_method, trainable_parameters

"""End-to-end checks that need neither transformers nor datasets.

A toy encoder stands in for BERT: same interface (forward(**batch) -> object with
.loss and .logits, a `classifier` attribute, query/value Linears for LoRA to
target), a few thousand parameters, runs in seconds on CPU. That is enough to
exercise every method and every intervention wired into run_method.
"""

class Output:

    def __init__(self, loss, logits):

        self.loss = loss
        self.logits = logits

class ToyBlock(nn.Module):

    def __init__(self, d):

        super().__init__()
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, x):

        h = torch.tanh(self.query(x) + self.value(x) + self.key(x))

        return x + self.out(h)

class ToyEncoder(nn.Module):

    """Deterministic on purpose -- no dropout, so fused and unfused curvature
    paths can be compared exactly rather than only in distribution."""

    def __init__(self, vocab=64, d=24, n_layers=2, num_labels=2):

        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([ToyBlock(d) for _ in range(n_layers)])
        self.classifier = nn.Linear(d, num_labels)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):

        x = self.embed(input_ids)

        for layer in self.layers:

            x = layer(x)

        if attention_mask is not None:

            mask = attention_mask.unsqueeze(-1).float()
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

        else:

            pooled = x.mean(dim=1)

        logits = self.classifier(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None

        return Output(loss, logits)

def make_build_fn(lora_r=4, lora_alpha=8.0, seed=0):

    def build_fn():

        torch.manual_seed(seed)
        model = ToyEncoder()
        model, lora_modules = inject_lora(model, target_names=('query', 'value'), r=lora_r, alpha=lora_alpha)

        for p in model.classifier.parameters():

            p.requires_grad_(True)

        return (model, lora_modules, None)

    return build_fn

def make_batches(n_batches, batch_size=8, seq_len=6, vocab=64, seed=0, shift=0):

    """A learnable toy task: label = whether the mean token id exceeds vocab/2."""

    g = torch.Generator().manual_seed(seed)
    batches = []

    for _ in range(n_batches):

        ids = torch.randint(0, vocab, (batch_size, seq_len), generator=g)
        labels = ((ids.float().mean(dim=1) + shift) > (vocab / 2)).long()
        batches.append({'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'labels': labels})

    return batches

def base_args(**overrides):

    args = argparse.Namespace(max_steps=12, eval_every=6, val_batches=2, ood_batches=2, lr=1e-2, rho=0.05, lora_r=4, lora_alpha=8.0, seed=0, curv_refresh=4, curv_power_iters=1, curv_beta=0.9, curv_mu=1.0, curv_k=3, fixed_prox_c=None, weight_decay=0.01, l2sp=0.0, ema_decay=0.0, lp_steps=0, lp_lr=None, wise_gammas=[], model_name='toy', batch_size=8, curv_batches=1, curv_track_all=False, measure_sharpness=0, final_ood_batches=0, power_iters_final=20, optimizer='adamw', sgd_momentum=0.9)

    for k, v in overrides.items():

        setattr(args, k, v)

    return args

def check(name, condition):

    status = 'ok  ' if condition else 'FAIL'

    print(f'  [{status}] {name}')

    if not condition:

        raise AssertionError(name)

def test_methods_run(device):

    print('\n-- every method runs and emits well-formed rows --')

    train = make_batches(20, seed=1)
    val = make_batches(4, seed=2)
    ood = make_batches(4, seed=3, shift=6.0)

    for method in ('lora', 'sam', 'curvature_prox', 'curvature_filter', 'random_prox'):

        rows = run_method(method, base_args(), train, val, ood, device, make_build_fn())

        check(f'{method}: produced rows', len(rows) > 0)
        check(f'{method}: schema matches CSV_KEYS', all((set(r.keys()) == set(CSV_KEYS) for r in rows)))
        check(f'{method}: losses are finite', all((r['val_loss'] == r['val_loss'] for r in rows)))

def test_sgd_optimizer(device):

    print('\n-- the sgd path (the metric the prox derivation assumes) works --')

    train = make_batches(20, seed=1)
    val = make_batches(4, seed=2)
    ood = make_batches(4, seed=3, shift=6.0)

    for method in ('lora', 'curvature_prox'):

        rows = run_method(method, base_args(optimizer='sgd'), train, val, ood, device, make_build_fn())

        check(f'sgd {method}: produced rows', len(rows) > 0)
        check(f'sgd {method}: losses are finite', all((r['val_loss'] == r['val_loss'] for r in rows)))

    adam = run_method('curvature_prox', base_args(fixed_prox_c=0.2), train, val, ood, device, make_build_fn())
    sgd = run_method('curvature_prox', base_args(fixed_prox_c=0.2, optimizer='sgd'), train, val, ood, device, make_build_fn())

    check('sgd: gives a different trajectory than adamw', abs(adam[-1]['val_loss'] - sgd[-1]['val_loss']) > 0)

def test_interventions(device):

    print('\n-- ema / l2sp / lp-ft / wise all take effect --')

    train = make_batches(20, seed=1)
    val = make_batches(4, seed=2)
    ood = make_batches(4, seed=3, shift=6.0)

    rows = run_method('lora', base_args(ema_decay=0.9), train, val, ood, device, make_build_fn())
    ema_rows = [r for r in rows if r['eval_kind'] == 'ema']
    raw_rows = [r for r in rows if r['eval_kind'] == 'raw']

    check('ema: emits ema rows', len(ema_rows) > 0)
    check('ema: differs from raw somewhere', any((e['val_loss'] != r['val_loss'] for e, r in zip(ema_rows, raw_rows[1:]))))

    rows = run_method('lora', base_args(wise_gammas=[0.0, 0.5, 1.0]), train, val, ood, device, make_build_fn())
    wise = {r['gamma']: r for r in rows if r['eval_kind'] == 'wise'}
    final_raw = [r for r in rows if r['eval_kind'] == 'raw'][-1]

    check('wise: one row per gamma', set(wise.keys()) == {0.0, 0.5, 1.0})
    check('wise: gamma=1 reproduces the raw model', abs(wise[1.0]['val_loss'] - final_raw['val_loss']) < 1e-6)
    check('wise: gamma=0 differs from gamma=1', abs(wise[0.0]['val_loss'] - wise[1.0]['val_loss']) > 0)

    plain = run_method('lora', base_args(l2sp=0.0), train, val, ood, device, make_build_fn())
    penal = run_method('lora', base_args(l2sp=50.0), train, val, ood, device, make_build_fn())

    check('l2sp: changes the trajectory', abs(plain[-1]['val_loss'] - penal[-1]['val_loss']) > 0)

    lpft = run_method('lora', base_args(lp_steps=8), train, val, ood, device, make_build_fn())

    check('lp-ft: runs and emits rows', len(lpft) > 0)
    check('lp-ft: changes the trajectory', abs(lpft[-1]['val_loss'] - plain[-1]['val_loss']) > 0)

def test_wise_is_weight_interpolation(device):

    print('\n-- wise gamma-scaling equals explicit weight interpolation --')

    build_fn = make_build_fn()
    model, lora_modules, _ = build_fn()

    with torch.no_grad():

        for m in lora_modules:

            m.B.normal_()

    batch = make_batches(1, seed=7)[0]
    gamma = 0.35

    # reference: materialize W0 + gamma * s * A @ B into a plain Linear
    ref = copy.deepcopy(model)
    ref_mods = [mod for mod in ref.modules() if hasattr(mod, 'frozen') and hasattr(mod, 'A')]

    with torch.no_grad():

        for m in ref_mods:

            m.frozen.weight.add_((gamma * m.scaling) * (m.A @ m.B).transpose(0, 1))
            m.A.zero_()
            m.B.zero_()

    model.eval()
    ref.eval()

    with torch.no_grad():

        with lora_scaled(lora_modules, gamma):

            scaled_logits = model(**batch).logits

        ref_logits = ref(**batch).logits

    err = (scaled_logits - ref_logits).abs().max().item()

    print(f'    max |logit difference| = {err:.3e}')
    check('wise: scaling the branch == interpolating the weights', err < 1e-4)

def test_fused_matches_unfused():

    print('\n-- fused single-forward curvature == unfused three-forward curvature --')

    from curvature_prox import make_curvature_prox_step

    train = make_batches(12, seed=1)
    traces = {}

    for fused in (True, False):

        build_fn = make_build_fn()
        model, lora_modules, _ = build_fn()
        torch.manual_seed(123)
        opt = torch.optim.AdamW(trainable_parameters(model), lr=1e-2, weight_decay=0.01)

        def loss_fn(m, b):

            return m(**b).loss

        torch.manual_seed(321)
        step_fn, _, state = make_curvature_prox_step(loss_fn, opt, lora_modules, mu=1.0, curv_refresh=3, curv_power_iter=1, curv_beta=0.9, fused=fused)
        model.train()
        losses = []
        lams = []

        for batch in train:

            losses.append(step_fn(model, batch))
            lams.append(state['lambda_hat'])

        traces[fused] = (losses, lams, [p.detach().clone() for p in trainable_parameters(model)])

    loss_err = max((abs(a - b) for a, b in zip(traces[True][0], traces[False][0])))
    lam_err = max((abs(a - b) for a, b in zip(traces[True][1], traces[False][1])))
    w_err = max((float((a - b).abs().max()) for a, b in zip(traces[True][2], traces[False][2])))

    print(f'    max |loss difference|       = {loss_err:.3e}')
    print(f'    max |lambda_hat difference| = {lam_err:.3e}')
    print(f'    max |weight difference|     = {w_err:.3e}')
    print(f'    lambda_hat trace (fused)    = {[round(x, 5) for x in traces[True][1][:6]]}')

    check('fused: identical loss trace', loss_err < 1e-6)
    check('fused: identical lambda_hat trace', lam_err < 1e-5)
    check('fused: identical final weights', w_err < 1e-6)
    check('fused: lambda_hat is actually nonzero', max(traces[True][1]) > 0)

def test_forward_counts():

    print('\n-- fused refresh really does cut forward passes --')

    from curvature_prox import make_curvature_prox_step

    train = make_batches(9, seed=1)
    counts = {}

    for fused in (True, False):

        build_fn = make_build_fn()
        model, lora_modules, _ = build_fn()
        opt = torch.optim.AdamW(trainable_parameters(model), lr=1e-2)
        calls = {'n': 0}

        def loss_fn(m, b):

            calls['n'] += 1
            return m(**b).loss

        torch.manual_seed(321)
        step_fn, _, _ = make_curvature_prox_step(loss_fn, opt, lora_modules, curv_refresh=3, fused=fused)
        model.train()

        for batch in train:

            step_fn(model, batch)

        counts[fused] = calls['n']

    print(f'    forwards over 9 steps (refresh every 3): fused={counts[True]}  unfused={counts[False]}')

    check('fused: one forward per step', counts[True] == 9)
    check('unfused: three forwards on each refresh step', counts[False] == 9 + 2 * 3)

def main():

    torch.manual_seed(0)
    device = torch.device('cpu')

    test_methods_run(device)
    test_sgd_optimizer(device)
    test_interventions(device)
    test_wise_is_weight_interpolation(device)
    test_fused_matches_unfused()
    test_forward_counts()

    print('\nall smoke tests passed')

if __name__ == '__main__':

    main()
