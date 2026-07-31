import torch

def lora_delta_sq(lora_modules):

    """Squared Frobenius norm of the total weight change from the pretrained model.

    A LoRA layer's effective weight is W0 + s * A @ B, so its deviation from the
    pretrained point is exactly s * A @ B. This is the quantity L2-SP penalizes --
    note it is NOT the same as weight decay on A and B separately, which shrinks
    the factors without directly constraining the product.

    Computed as s^2 * tr((A^T A) (B B^T)) so the (in_features x out_features)
    product is never formed: both Gram matrices are only (r x r).
    """

    total = None

    for m in lora_modules:

        AtA = m.A.transpose(0, 1) @ m.A
        BBt = m.B @ m.B.transpose(0, 1)
        term = (m.scaling ** 2) * (AtA * BBt).sum()
        total = term if total is None else total + term

    if total is None:

        return torch.zeros(())

    return total

def l2sp_penalty(lora_modules, coef):

    """0.5 * coef * ||W - W_pretrained||_F^2, summed over LoRA layers."""

    if (coef == 0.0):

        return None

    return 0.5 * float(coef) * lora_delta_sq(lora_modules)

if __name__ == '__main__':

    import torch.nn as nn
    from lora import LoRALinear

    torch.manual_seed(0)

    mods = [LoRALinear(nn.Linear(16, 12), r=4, alpha=8.0), LoRALinear(nn.Linear(12, 20), r=3, alpha=6.0)]

    # B is zero-initialized, so the delta must be exactly zero at init
    assert float(lora_delta_sq(mods)) == 0.0, 'delta should vanish at init'

    with torch.no_grad():

        for m in mods:

            m.B.normal_()

    cheap = float(lora_delta_sq(mods))
    explicit = float(sum(((m.scaling * (m.A @ m.B)).pow(2).sum() for m in mods)))

    print(f'gram-trace form : {cheap:.8f}')
    print(f'explicit ||sAB||_F^2 : {explicit:.8f}')
    print(f'relative error  : {abs(cheap - explicit) / explicit:.3e}')

    assert abs(cheap - explicit) < 1e-4 * explicit, 'gram-trace identity is wrong'

    loss = lora_delta_sq(mods)
    loss.backward()

    assert all((m.B.grad is not None and m.B.grad.abs().sum() > 0 for m in mods)), 'penalty must be differentiable'

    print('matches explicit form and is differentiable w.r.t. A and B')
