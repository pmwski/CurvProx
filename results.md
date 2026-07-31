# Results

Curvature-directed gradient damping for LoRA fine-tuning, SST-2 → Amazon Polarity (OOD).

---

## 1. Setup — the answers to "what were the settings"

Shared by every run:

| setting | value |
|---|---|
| **batch size** | **32** (max_len 128) |
| **LR schedule** | **none** — constant, no warmup, no decay |
| **gradient clipping** | **OFF**, and it has never been on (no `clip_grad_norm_` / `clip_grad_value_` anywhere in the repo) |
| model | `prajjwal1/bert-small` (4 layers, hidden 512, vocab 30522) |
| adapter | LoRA r=8, α=16 (scaling 2.0) on every `query` and `value` projection — 8 modules, 65,536 trainable params |
| classifier head | trained, not frozen — 1,026 params (1.54% of trainable) |
| steps | 1500 (≈ 0.71 epochs of SST-2) |
| seeds | 3 per config, paired across arms |
| curvature refresh | every 10 steps, 1 power iteration, EMA β=0.9 on `v` |
| tokenizer | `bert-base-uncased` (bert-small reuses its exact vocab) |

### Optimizers

Two were used. Every AdamW arm shares one setting; every SGD arm shares another.

| | **AdamW** (main results) | **SGD** (section 5) |
|---|---|---|
| **η (learning rate)** | **5e-4** | **1e-3** |
| **2/η** | **4000** | **2000** |
| momentum / β₁ | β₁ = 0.9 | momentum = **0.9** |
| second moment / β₂ | β₂ = 0.999 | — |
| ε | 1e-8 | — |
| **weight decay** | **0.01** (decoupled) | **0.0** |
| nesterov | — | False |
| dampening | — | 0 |
| amsgrad | False | — |
| LR tuned? | **no** — 5e-4 was inherited, never swept | **no** — swept 1e-3/1e-2/1e-1/1.0 but the sweep was cut short at 1e-3 |
| tracked coordinates | full (newest) / adapter-only (older) | adapter-only |

Both use PyTorch defaults for anything not listed. Momentum is **on** in both cases (AdamW's `betas`
were never overridden).

**Why SGD's weight decay is 0 and AdamW's is 0.01:** AdamW applies decoupled decay while SGD folds
it into the gradient, so holding the same number across optimizers would have silently changed the
regularization strength alongside the learning rate. Zeroing it keeps the SGD arms internally
consistent — but it does mean `sgd_lora` differs from `main_lora` in decay as well as optimizer, so
the SGD block should be read *within itself*, not against the AdamW numbers.

**On clipping:** because it was never enabled, there is no on/off comparison to report. That remains
an experiment to run, and it matters here — without clipping nothing bounds the step when curvature
approaches the stability threshold, which is exactly the regime in question.

**On the AdamW learning rate:** 5e-4 constant was inherited from the original pilot and never tuned.
Val accuracy plateaus around 0.82 by step ~900 and then oscillates ±0.017 between probes, which is
the signature of bouncing at a too-large constant LR rather than settling into a minimum. This is
worth fixing before drawing conclusions about *flatness*, since sharpness arguments assume a
converged basin.

---

## 2. The method in one line

Each step, estimate the top Hessian eigenvector `v`, then damp the gradient along it:

```
g  ←  g − c · (vᵀg) · v
```

`c = 0` is plain LoRA. `c = 1` removes the sharp direction entirely. `c` can be **fixed**, or
**dynamic** via `c = μ·η·λ̂ / (1 + μ·η·λ̂)`, where `λ̂ = vᵀHv` is the measured sharpness.

This is the same family as **Zakarin & Singh, arXiv:2505.11972** — `c=0` is SGD, `c=1` is their
Bulk-SGD, `c<0` is toward their Dom-SGD.

---

## 3. Main results — dynamic c, full-parameter tracking, 20,000-example OOD eval

These are the trustworthy numbers. Everything is 3 paired seeds, and OOD is measured on 20,000
examples so measurement noise is small. This utilizes AdamW.

The full sweep runs from **Dom-SGD** (`c < 0`, amplify along the sharp direction) through plain LoRA
(`c = 0`) to **Bulk-SGD** (`c > 0`, damp it).

| arm | c | λ_max | **val acc** | **OOD acc** | OOD vs LoRA |
|---|---|---|---|---|---|
| curv_prox μ=−120 | −0.862 | **37.09** | 0.8218 ± 0.0138 | 0.7972 ± 0.0061 | +0.0013 ± 0.0034 |
| curv_prox μ=−30 | −0.536 | **36.79** | 0.8233 ± 0.0096 | 0.7950 ± 0.0015 | −0.0008 ± 0.0033 |
| curv_prox μ=−8 | −0.215 | 41.03 | 0.8245 ± 0.0070 | 0.7938 ± 0.0064 | −0.0020 ± 0.0030 |
| **LoRA baseline** | **0** | **40.66** | **0.8241** ± 0.0071 | **0.7958** ± 0.0046 | — |
| curv_prox μ=8 | 0.215 | 42.87 | 0.8287 ± 0.0059 | 0.7942 ± 0.0022 | −0.0017 ± 0.0030 |
| curv_prox μ=30 | 0.536 | 47.28 | 0.8268 ± 0.0064 | 0.7948 ± 0.0057 | −0.0010 ± 0.0013 |
| curv_prox μ=120 | 0.862 | **61.64** | 0.8256 ± 0.0030 | **0.7878** ± 0.0022 | **−0.0080 ± 0.0024** |

**Plain-language reading:**

1. **`c` is a working sharpness dial, in both directions.** λ_max moves monotonically across a
   **1.68× range**: 36.8 at `c = −0.54` up to 61.6 at `c = +0.86`. Damping sharpens the model;
   amplifying flattens it. The mechanism is real and its sign is controllable.
2. **Damping (`c > 0`) makes the model sharper — the opposite of the motivation.** At the edge of
   stability, cutting the effective step along `v` by `(1−c)` raises the stability threshold there
   from `2/η` to `2/(η(1−c))`, so sharpness is free to grow further before training destabilizes.
   `c` is effectively a per-direction learning rate.
3. **Sharpening hurts OOD.** At `c = 0.862` OOD drops 0.8 points at 3.3× its standard error — the
   only effect in this project that clearly clears the noise floor.
4. **Flattening does not help.** The flattest arms (λ_max ≈ 36.8–37.1, ~9% below baseline) give
   **+0.0013 ± 0.0034** — indistinguishable from zero.
5. **In-distribution accuracy is flat everywhere** (0.822–0.829 across all seven arms). Whatever is
   happening affects robustness only, not fitting.

**The conclusion this forces:** the sharpness→OOD relationship is **asymmetric**. Excess sharpness
hurts, but reducing sharpness below the baseline buys nothing. Sharpness behaves like a constraint
you can violate, not a lever you can pull — which means "flatter ⇒ generalizes better" does not hold
as a usable design principle here, even though "much sharper ⇒ generalizes worse" does.

The effect sizes are asymmetric too: damping raises sharpness 1.52×, amplifying only lowers it 0.91×.
That is also what EoS predicts — raising the threshold lets sharpness grow into it, but lowering the
threshold can only push down to whatever curvature the loss surface actually has.

---

## 4. Older results — fixed/small c, adapter-only tracking, 1024-example OOD eval

Not comparable to the table above: different eval size, different tracked coordinates, and a much
smaller `c`. Reported for completeness.

| arm | c | **val acc** | **OOD acc** |
|---|---|---|---|
| LoRA | 0 | 0.8241 ± 0.0071 | 0.8063 ± 0.0061 |
| SAM (ρ=0.02, tuned) | — | 0.8264 ± 0.0035 | 0.8086 ± 0.0069 |
| random_prox c=0.02 *(control)* | 0.02 | 0.8225 ± 0.0060 | 0.8060 ± 0.0090 |
| curv_prox c=0.02 | 0.02 | 0.8179 ± 0.0057 | **0.8148** ± 0.0079 |
| curv_prox c=0.02, 4-batch HVP | 0.02 | 0.8179 ± 0.0068 | 0.8128 ± 0.0117 |
| curv_prox dynamic μ=1 | ~0.02 | 0.8179 ± 0.0050 | 0.8125 ± 0.0075 |
| curv_prox c=0.05 | 0.05 | 0.8202 ± 0.0064 | 0.8115 ± 0.0082 |

**The one positive signal in the project lives here:** pooling all four curvature configs and
comparing against `random_prox` at *matched* damping strength gives **+0.0069 ± 0.0006**, with all
three seeds agreeing and 11 of 12 individual runs above the control. At tiny `c`, damping along the
*curvature* direction beats damping along a *random* direction.

Caveat: a noise-floor check — two runs of an algorithmically **identical** method — differed by
+0.0091. So the ±0.009 resolution of a 1024-example probe is the same size as this effect. Treat it
as suggestive, not established.

Also note these two tables disagree in sign only because the doses differ: `c ≈ 0.02` is slightly
positive-but-noisy, `c = 0.86` is reliably negative. One monotone curve, not a contradiction.

---

## 5. SGD arms — testing the method under the optimizer its math assumes

**Why this matters.** The damping coefficient

```
c = μ·η·λ̂ / (1 + μ·η·λ̂)
```

is the *exact* minimizer of a proximal problem with a Euclidean trust region:

```
δ* = argmin_δ  gᵀδ + (1/2η)‖δ‖² + (μλ/2)(vᵀδ)²
```

The `(1/2η)‖δ‖²` term **is** the SGD trust region. Redo the same problem in Adam's metric
(`P = diag(1/(√v̂+ε))`) and three things change: the correction should run along **`Pv`** not `v`,
the coefficient should carry **`vᵀPv`**, and the projection should use **`vᵀPg`**. So applying the
plain formula under AdamW leaves an uncontrolled residual along `v` — at `c = 1` the realized update
is *not* orthogonal to `v`. Running SGD makes the existing math exactly correct.

**Settings:** η = 1e-3, momentum 0.9, **weight decay 0** (AdamW's decay is decoupled while SGD folds
it into the gradient, so holding 0.01 fixed across optimizers would have changed the regularization
strength along with the optimizer). 3 paired seeds.

### 5a. Fixed c, full-parameter tracking, 20,000-example OOD eval

Same doses, same tracked coordinates, same eval size and same sharpness measurement as section 3 —
so this is a row-for-row replica of the main table differing **only in the optimizer**.

| arm | c | λ_max | **val acc** | **OOD acc** | OOD vs LoRA | train loss |
|---|---|---|---|---|---|---|
| **LoRA baseline** | 0 | 95.46 | **0.8036** ± 0.0021 | **0.7843** ± 0.0077 | — | 0.3944 |
| curv_prox | 0.215 | 110.76 | 0.8067 ± 0.0023 | 0.7853 ± 0.0108 | +0.0010 ± 0.0031 | 0.3948 |
| curv_prox | 0.536 | 143.41 | 0.8121 ± 0.0078 | 0.7887 ± 0.0049 | +0.0043 ± 0.0028 | 0.3915 |
| curv_prox | 0.862 | **222.79** | 0.8113 ± 0.0044 | **0.7937** ± 0.0059 | **+0.0093 ± 0.0019** | 0.3946 |

**This is the strongest result in the project — and it points the opposite way from section 3.**

1. **OOD improves monotonically with `c`**: +0.0010 → +0.0043 → **+0.0093**, the last at **4.9× its
   standard error**. Under AdamW the same doses gave −0.0017 → −0.0010 → −0.0080.
2. **The sharpness law is far closer to theory here.** λ_max ratios are 1.16 / 1.50 / **2.33×**
   against predicted `1/(1−c)` = 1.27 / 2.16 / 7.25 — versus AdamW's weak 1.05 / 1.16 / 1.52×. With
   the proximal math exact and no preconditioner distorting the correction, the mechanism is roughly
   **3× stronger**, which is direct evidence for the `Pv` argument above.
3. **It is not an acceleration or underfitting artifact.** Train loss is flat across every arm
   (0.3915–0.3948), and val_acc trajectories converge to the same plateau by step 900:

   ```
   step:        300    600    900   1200   1500
   c=0.000    0.765  0.785  0.807  0.798  0.804
   c=0.215    0.772  0.780  0.807  0.798  0.807
   c=0.536    0.773  0.794  0.811  0.800  0.812
   c=0.862    0.780  0.792  0.810  0.800  0.811
   ```

   Identical training loss with better val *and* better OOD is a genuine generalization gain, not
   "trained further."
4. **But sharpness went UP, not down.** λ_max more than doubles across the sweep while OOD improves.
   So whatever is helping, **it is not flatness** — the mechanism cannot be the one that motivated
   the project.

**The critical gap:** the matched random-direction control (`sgdfix_randprox_c0.536`) was **not run**
— the sweep was stopped at 11/15. Without it we cannot say whether this is curvature-*directed* or
whether damping along *any* direction at `c = 0.54` would do the same. Given that the analogous
AdamW control (`random_prox`) turned an apparent +0.62% into a null, **this control is mandatory
before the result can be claimed.** It is 3 runs, ~12 minutes.

### 5b. Dynamic c, adapter-only coordinates, 1024-example OOD eval (older)

| arm | **val acc** | **OOD acc** | OOD vs LoRA |
|---|---|---|---|
| LoRA | 0.8036 ± 0.0021 | 0.7936 ± 0.0125 | — |
| curv_prox dynamic | 0.8044 ± 0.0037 | 0.7829 ± 0.0254 | −0.0107 ± 0.0132 |

Per seed: −0.0371 / +0.0010 / +0.0039. Negative, but driven entirely by seed 0 collapsing 3.7 points
while the other two are flat — not a clean result, and superseded by 5a, which uses better
coordinates and a 20× larger eval set.

**Caveats on all SGD arms:**

- **SGD's learning rate was never tuned.** η=1e-3 was the one value verified to train (val 0.804),
  but the LR sweep was cut short. All arms share the same η, so the *relative* comparison holds.
- SGD is **less converged than AdamW** at 1500 steps (val 0.804 vs 0.824), so the two blocks are in
  different training regimes — a plausible reason the sign of the OOD effect differs between them.
- λ̂ under SGD is larger (median 112 vs AdamW's 37) and `λ_max/(2/η)` reaches 0.11 at `c = 0.862`,
  the closest any run gets to the stability threshold.
- `random_prox` in **dynamic** mode is degenerate everywhere: a random direction's Rayleigh quotient
  estimates the *mean* eigenvalue, which is ≈ 0 and gets clamped by `max(λ, 0)`, giving `c = 0`. It
  is only a valid control at fixed `c`.

---

## 6. Sharpness measurements — is this the edge of stability?

| arm | coords | λ̂ median | **λ̂ / (2/η)** |
|---|---|---|---|
| curv_prox μ=8 | full | 68.3 | 0.017 |
| curv_prox μ=30 | full | 77.2 | 0.019 |
| curv_prox μ=120 | full | 100.6 | 0.025 |
| curv_prox μ=1 | adapter | 37.3 | 0.009 |
| fixed c=0.02 / 0.05 | adapter | 29–38 | 0.007–0.009 |
| SGD curv_prox | adapter | 112.1 | 0.056 |

Raw λ̂ sits **40–140× below 2/η**, so by the plain gradient-descent criterion these runs are not at
the edge. Two measurements say otherwise once the right operator is used:

- **λ_max scales as 1/η.** Dropping η from 5e-4 to 2e-4 (2.5×) moved λ_max 83.0 → 207.4 = **2.50×**,
  near-exact inverse scaling. That is the edge-of-stability signature regardless of the constant.
- **Preconditioned sharpness is near threshold.** `λ_max(P^½ H P^½) / (2/η)` = **0.65, 0.62, 0.39**
  for η = 5e-4, 2e-4, 1e-4. Under Adam this is the quantity the threshold applies to, not raw `H`.

### λ̂ over training, per seed

Typical shape: a spike early, then decay, with 2–3× swings between adjacent probes from
single-minibatch estimation noise.

```
curv_prox μ=8   (full coords)   step:   300    600    900   1200   1500
                seed 0                 74.6   67.6   68.3   62.2   51.4
                seed 1                 81.1   73.9   54.5   75.9   45.8
                seed 2                115.9   68.5   45.2   63.3   51.3

curv_prox μ=120 (full coords)   seed 0 110.2  114.1  123.4   83.6   72.9
                                seed 1 119.2  143.1   70.0   98.8   59.3
                                seed 2 155.1  100.9   64.2   92.7   68.5

curv_prox μ=1   (adapter only)  seed 0  50.2   51.1   47.8   33.1   26.8
                                seed 1  41.9   41.4   22.4   34.7   18.9
                                seed 2  65.1   43.8   38.1   34.2   25.2
```

Higher μ shifts the whole series up — the dose-response again.

---

## 7. Is λ̂ measured in adapter coordinates?

**It depends on the run, and this changed partway through the project.**

- **Older runs** (all fixed-`c`, dynamic μ=1, all SGD arms): **yes, adapter only** — LoRA `A`/`B`
  across all modules, classifier head excluded.
- **Newest `dyn_*` runs**: **no** — full trainable set (LoRA + head), via `--curv_track_all`.

This matters a lot:

> **The classifier head is 1.54% of trainable parameters but carries 56% of the top eigenvector's
> energy** (0.35 at step 200 → 0.55 at step 600 → 0.56 at step 1200).

So every adapter-coordinate λ̂ above is measuring a substantially flatter subspace than the one that
actually governs training, and the older runs were damping only about half of the sharp direction.
Including the head raised measured λ̂ by ~10× on a toy check and made the sharpness dose-response
visible for the first time.

**Adapter-coordinate λ̂ is also not gauge-invariant.** The reparameterization `(A, B) → (cA, B/c)`
leaves the function and the loss exactly unchanged but rescales the Hessian blocks by `c∓²`. So a
rising or falling adapter-coordinate λ̂ cannot be distinguished from drift in the A/B norm balance.
Full-coordinate λ_max does not have this problem.

---

## 8. Validation that the machinery is correct

Worth stating up front in any writeup, because the headline result is negative:

- **The eigenvector tracker works.** cos(tracked `v`, converged top eigenvector) = **0.81–0.90**,
  against a chance level of **0.005**. It leaves its random initialization by step 100.
- **That 0.85 is a ceiling, not a defect.** Two exactly-converged eigenvectors computed on
  *different* minibatches agree with each other only **0.79–0.93** — the target itself is smeared by
  batch noise, and the tracker is already as aligned as any single-batch estimate could be.
- **Averaging the HVP over 4 batches** raises alignment 0.859 → 0.898 and curvature captured
  74% → 81%, at 1.9× cost — and produced **no** accuracy gain (−0.0020 ± 0.0039). Better direction
  estimation not improving generalization is direct evidence against the mechanism.
- **SAM was properly tuned** before being used as a baseline: ρ swept over {0.005 … 0.2}, selected on
  **val** accuracy (never OOD). It is flat from 0.005–0.1 and degrades at 0.2, so ρ=0.02 vs the
  default 0.05 differs by 0.0016 — "SAM wasn't tuned" is ruled out.
- **Curvature refreshes were fused** to one forward pass instead of three, verified bit-identical.
  Beyond speed this fixed a real bug: with dropout, the three separate forwards measured `v`, `λ̂`,
  and the corrected gradient on three *different* stochastic loss surfaces.

---

## 9. Summary

**What is established:**

1. **`c` is a working bidirectional sharpness controller.** λ_max spans 36.8 → 61.6 (1.68×)
   monotonically as `c` goes from −0.54 to +0.86. Damping sharpens; amplifying flattens.
2. **Damping the sharp direction sharpens the model** — the opposite of the project's motivation.
   Explained by the edge-of-stability mechanism: `c` acts as a per-direction learning rate.
3. **Sharpening hurts OOD** (−0.0080 ± 0.0024 at `c = 0.862`), the only effect that clears the noise.
4. **Flattening does not help OOD** (+0.0013 ± 0.0034 at the flattest setting).
5. In-distribution accuracy is unaffected throughout (0.822–0.829).
6. The classifier head is 1.5% of parameters but carries 56% of the top eigenvector.
7. The estimator is verified correct and operating at its minibatch-noise ceiling.

8. **Under SGD the sign flips: damping *helps* OOD**, monotonically, up to **+0.0093 ± 0.0019**
   (4.9 SEM) at `c = 0.862` — with train loss flat, so it is a real generalization gain rather than
   extra fitting. The sharpness law is also ~3× stronger there (2.33× vs AdamW's 1.52×), as the
   `Pv` argument predicts.

**What is NOT established:**

- **Whether the SGD gain is curvature-directed.** The matched random-direction control was not run
  (sweep stopped at 11/15). The analogous AdamW control turned an apparent +0.62% into a null, so
  this is the single most important missing measurement in the project.
- That curvature-directed damping beats plain LoRA under **AdamW** at any setting. The one positive
  signal there (+0.0069 vs a matched random control, at tiny `c`) sits at the noise floor.
- **Any consistent sharpness→OOD law.** Damping raises λ_max under *both* optimizers, but OOD moves
  **down** under AdamW and **up** under SGD. λ_max therefore cannot be the mediator — something that
  differs between the two settings is doing the work, and the most likely candidate is that AdamW is
  converged at 1500 steps (val 0.824) while SGD is not (val 0.804).

**The honest framing:** `c` is a genuine, bidirectional, well-measured sharpness controller, and the
project instrumented the mediator rather than assuming it. But the two optimizers give **opposite**
signs for the same intervention at the same doses, which rules out the flatness story in both
directions: under AdamW damping sharpens and hurts; under SGD damping sharpens and helps. Whatever
mechanism produces the SGD gain, it is not flatness.

**Remaining experiments**, in order of value:

1. **LR schedule.** Everything above ran at a constant η where val oscillates ±0.017 — the model
   never settles into a minimum. Flatness claims assume a converged basin, so this is the biggest
   threat to the interpretation.
2. **Fixed-`c` under SGD** (queued) — does the `c → λ_max` law hold at the predicted `1/(1−c)` when
   the proximal math is exact and no preconditioner distorts the correction? The AdamW sweep came in
   at 1.52× where theory said 7.25×.
3. **Adam-metric version of the update** — correction along `Pv`, coefficient carrying `vᵀPv`.
4. **`curvature_filter` with `--curv_track_all`** — the k>1 dominant subspace, never yet run with the
   classifier head included.

---

## Reproducing

```bash
# dynamic c, full-parameter tracking, big OOD eval, sharpness measured
python pilot_convergence.py --methods curvature_prox --curv_track_all --curv_mu 30 \
    --model_name prajjwal1/bert-small --tokenizer_name bert-base-uncased \
    --max_steps 1500 --eval_every 300 --final_ood_batches 625 --measure_sharpness 4 \
    --seed 0 --out_csv runs/dyn_curvprox_mu30_seed0.csv

python analyze.py --run_dir runs --eval_kind raw --baseline dyn_lora
python diagnose_tracker.py     # is the tracker finding the eigenvector?
python eos_probe.py            # does c control sharpness?
```
