# CurvProx — curvature-directed gradient damping for LoRA fine-tuning

Does damping the gradient along the sharpest Hessian direction improve out-of-distribution
generalization? This repo fine-tunes BERT with LoRA on SST-2, evaluates OOD on Amazon Polarity, and
tests that question against the controls needed to actually answer it.

**Findings are in [results.md](results.md).** Short version: the damping coefficient `c` is a working
bidirectional *sharpness controller* — λ_max spans a 1.68× range as `c` goes from −0.54 to +0.86 —
but damping **raises** sharpness rather than lowering it, and the OOD effect has **opposite sign
under AdamW and SGD**. So λ_max is not the mediator, and the flatness story that motivates the
method does not survive measurement.

---

## The method

Each step, estimate the top Hessian eigenvector `v` by power iteration, then damp the gradient along
it before the optimizer sees it:

```
g  ←  g − c · (vᵀg) · v
```

`c` can be **fixed** (`--fixed_prox_c`) or **curvature-scaled** (`c = μ·η·λ̂ / (1 + μ·η·λ̂)`, set by
`--curv_mu`), where `λ̂ = vᵀHv` is the measured sharpness.

This is the interpolated Dom/Bulk gradient family of
[Zakarin & Singh, arXiv:2505.11972](https://arxiv.org/abs/2505.11972): `c = 0` is plain SGD, `c = 1`
projects the gradient entirely out of the dominant subspace (their **Bulk-SGD**), and `c < 0`
amplifies along it instead (toward their **Dom-SGD**). Negative `c` is supported.

The coefficient is the exact minimizer of `gᵀδ + (1/2η)‖δ‖² + (μλ/2)(vᵀδ)²`. That `(1/2η)‖δ‖²` trust
region is the **SGD** one — under AdamW the correction should run along `Pv` with a coefficient
carrying `vᵀPv`, so `--optimizer sgd` is the setting where the math is exact.

## Setup

```bash
pip install -r requirements.txt
```

Datasets and weights download on first run into `datasets/` (gitignored, ~3 GB — `paths.py` pins
`HF_HOME` there).

## Quickstart

```bash
# one training run: curvature damping, full-parameter tracking, big final OOD eval, sharpness measured
python pilot_convergence.py --methods curvature_prox --curv_track_all --curv_mu 30 \
    --model_name prajjwal1/bert-small --tokenizer_name bert-base-uncased \
    --max_steps 1500 --eval_every 300 \
    --final_ood_batches 625 --measure_sharpness 4 \
    --seed 0 --out_csv runs/curvprox_mu30_seed0.csv

# aggregate with paired per-seed deltas
python analyze.py --run_dir runs --eval_kind final --baseline dyn_lora
```

Swap `--methods` for `lora` / `sam` / `random_prox` / `curvature_filter`.

`--tokenizer_name` is needed for the small BERT checkpoints: they reuse bert-base-uncased's exact
30522-token vocab but ship no fast tokenizer, which `transformers>=5` will not convert.

### Output format

One CSV row per probe step **per evaluation**. `eval_kind` says which weights produced the row:

| `eval_kind` | meaning |
|---|---|
| `raw` | the live weights |
| `ema` | the weight EMA (`--ema_decay`) |
| `wise` | WiSE-FT interpolation at `gamma` (`--wise_gammas`) |
| `ema_wise` | both |
| `final` | one large end-of-training OOD eval (`--final_ood_batches`) |
| `sharpness` | final λ_max, in `lam_raw` and `lam_pc` (`--measure_sharpness`) |

## Flags

### Curvature

```
--fixed_prox_c C      fixed damping coefficient, clamped to [-2.0, 0.95].
                      c>0 damps along v (toward Bulk-SGD); c<0 amplifies (toward Dom-SGD).
--curv_mu MU          strength for the curvature-scaled rule when --fixed_prox_c is unset.
                      Negative mu gives negative c of the same magnitude.
--curv_track_all      track and damp over ALL trainable params, not just the LoRA block.
                      Matters a lot: the classifier head is 1.5% of trainable params but
                      carries ~56% of the top eigenvector's energy.
--curv_refresh N      re-estimate v every N steps (default 10)
--curv_power_iters N  power iterations per refresh (default 1)
--curv_beta B         EMA factor on v (default 0.9)
--curv_batches N      average the HVP over N recent batches. Single-minibatch top
                      eigenvectors agree with each other only ~0.8-0.9, so the estimate
                      is sampling-limited rather than iteration-limited.
--curv_k K            curvature_filter only: number of tracked directions
```

### Optimizer

```
--optimizer adamw|sgd   sgd is the metric the proximal derivation of c assumes
--lr / --weight_decay   learning rate and decay
--sgd_momentum M        momentum for --optimizer sgd (default 0.9)
```

### Baselines and regularizers

These wrap any `--methods` choice. Apply them to **every** arm or none — applying one to a single arm
confounds the curvature comparison.

```
--l2sp COEF           penalize ||W - W_pretrained||^2, i.e. the LoRA delta s*A@B,
                      computed via (r x r) Gram matrices so the full product is never formed
--ema_decay D         bias-corrected weight EMA over adapter + head
--lp_steps N          LP-FT: train the classifier head alone for N steps first (--lp_lr)
--wise_gammas 0,0.5,1 WiSE-FT interpolation at the final step. With a frozen base,
                      interpolating weights is exactly scaling the LoRA branch
--rho R               SAM radius -- tune it (`sweep.py --preset sam_rho`), don't trust 0.05
```

`--ema_decay` and `--wise_gammas` are **evaluation-time only** — neither perturbs the training
trajectory, so they can be enabled everywhere for free.

`--wise_gammas 0` is *not* zero-shot: the classifier head is trained from a random init and is not
interpolated, so `gamma=0` is a linear probe on frozen features.

### Measurement

```
--final_ood_batches N  one large OOD eval at the last step. Strongly recommended: a
                       1024-example probe resolves ~0.001, smaller than the effects here,
                       and gives a +-0.009 noise floor
--measure_sharpness N  final lambda_max over all trainable params, raw and Adam-preconditioned,
                       with the HVP averaged over N batches
--power_iters_final N  power iterations for that measurement (default 100)
```

## Sweeps

```bash
python sweep.py --preset sam_rho   --seeds 0,1,2         # tune SAM's radius first
python sweep.py --preset reg       --seeds 0,1,2         # cheap-regularizer baselines
python sweep.py --preset main      --seeds 0,1,2 --best_rho <from sam_rho>
python sweep.py --preset auto      --seeds 0,1,2         # curvature-scaled c, mu sweep
python sweep.py --preset stack     --seeds 0,1,2 --stack_c <..> --stack_l2sp <..>
python sweep.py --preset sgd_lr    --seeds 0,1,2         # retune LR for SGD
python sweep.py --preset sgd_main  --seeds 0,1,2 --sgd_lr <from sgd_lr>
```

Runs are independent processes writing one CSV each, so an interrupted sweep resumes — existing CSVs
are skipped unless `--overwrite`. Use `--dry_run` to print the commands.

**Pick `--best_rho`, `--sgd_lr` and the `--stack_*` values on `val_acc`, never on `ood_acc`** —
selecting on the OOD probe leaks the quantity being measured.

`analyze.py` reports the final-step value by default; `--select best` picks the step with the highest
OOD accuracy, which *is* OOD model selection and inflates noisy arms most, so treat it as diagnostic
only. `--baseline TAG` gives paired per-seed deltas, which is the comparison that matters given how
large seed variance is here.

## Diagnostics

```bash
python diagnose_tracker.py   # is the tracker actually finding the top eigenvector?
python eos_probe.py          # does c control sharpness? is this the edge of stability?
```

`diagnose_tracker.py` compares the tracked `v` against a converged reference (many plain power
iterations on one retained graph) and reports cosine alignment, the Rayleigh ratio, and the chance
baseline. Measured: **cos 0.81–0.90 against a chance level of 0.005** — and two exact references
computed on *different* minibatches agree only 0.79–0.93 with each other, so that is the noise
ceiling, not a defect.

`eos_probe.py` trains each arm and measures final λ_max over all trainable params, both raw and
Adam-preconditioned (`P^{1/2} H P^{1/2}`), against the `2/η` threshold.

## Testing

```bash
python smoke_test.py     # end-to-end; needs neither transformers nor datasets
python hvp.py            # HVP / Rayleigh quotient vs a closed-form Hessian
python ema.py            # EMA bias correction vs closed form
python regularizers.py   # L2-SP Gram identity vs explicit ||sAB||_F^2
python lora.py           # LoRA injection and trainable-parameter accounting
```

`smoke_test.py` drives the real `run_method` against a toy encoder, so the training logic — every
method, the SGD path, EMA, L2-SP, LP-FT, WiSE-FT, and fused-vs-unfused equivalence — is covered
without downloading BERT or SST-2.

## Files

| file | role |
|---|---|
| `pilot_convergence.py` | training runner |
| `sweep.py`, `analyze.py` | config grids, paired aggregation |
| `curvature_prox.py`, `curvature_filter.py`, `random_prox.py`, `sam.py` | methods |
| `tracker.py`, `subspace_tracker.py` | power-iteration curvature estimators |
| `hvp.py` | Hessian-vector products reusing one forward pass |
| `ema.py`, `regularizers.py` | weight EMA, L2-SP penalty |
| `lora.py`, `model.py`, `data.py`, `paths.py` | model / data layer |
| `diagnose_tracker.py`, `eos_probe.py` | diagnostics |
| `smoke_test.py` | dependency-free end-to-end tests |
| `runs/` | every CSV behind `results.md` |

## Notes

**Curvature cost.** Refreshes used to call `loss_fn` three times (update gradient, eigenvector
rotation, Rayleigh quotient). They now build one graph with `create_graph=True` and reuse it — one
forward per step instead of three. Beyond the speedup this fixed a correctness bug: with dropout
active, three forwards meant `v`, `λ̂`, and the corrected gradient were each measured on a *different*
stochastic loss surface. Pass `fused=False` to the step constructors to recover the old behavior.

**`random_prox` is only a valid control at fixed `c`.** In curvature-scaled mode a random direction's
Rayleigh quotient estimates the *mean* eigenvalue, which is ≈ 0 and gets clamped by `max(λ, 0)`,
giving `c = 0` — i.e. it silently becomes plain LoRA.

**λ̂ in adapter coordinates is not gauge-invariant.** `(A, B) → (cA, B/c)` leaves the function and the
loss unchanged but rescales the Hessian blocks, so adapter-coordinate sharpness depends on an
arbitrary parameterization the optimizer can drift. `--curv_track_all` avoids this.

**No LR schedule and no gradient clipping** anywhere. Both are absent by design-inertia rather than
by choice; see the caveats in `results.md`.
