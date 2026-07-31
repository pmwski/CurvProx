# set up
pip install -r requirements.txt

# to run a training
python pilot_convergence.py --methods curvature_prox --fixed_prox_c 0.10 --seed 0 \
    --max_steps 1500 --eval_every 50 \
    --out_csv runs_sweep_c/curvprox_c0.10_seed0.csv

swap `--methods` for `lora` / `sam` / `random_prox` / `curvature_filter`.
and `--fixed_prox_c` for `lora` and `sam`.

CSV has one row per probe step per evaluation, with `train_loss`, `val_acc`,
`ood_acc`, `lambda_hat`, plus `eval_kind` and `gamma` identifying which weights
were evaluated (`raw`, `ema`, `wise`, `ema_wise`).

# baselines and regularizers

All of these wrap any `--methods` choice, so apply them to every arm or none --
applying them to one arm alone confounds the curvature comparison.

    --lr / --weight_decay     AdamW learning rate and decoupled decay
    --l2sp COEF               penalize ||W - W_pretrained||^2, i.e. the LoRA
                              delta s*A@B, computed via (r x r) Gram matrices
    --ema_decay D             bias-corrected weight EMA over adapter + head;
                              logged as extra eval_kind=ema rows
    --lp_steps N              LP-FT: train the classifier head alone for N steps
                              before fine-tuning (--lp_lr for its own LR)
    --wise_gammas 0,0.5,1     WiSE-FT interpolation, evaluated at the final step.
                              With a frozen base, interpolating weights is
                              exactly scaling the LoRA branch, so no second copy
                              of the backbone is needed.
    --rho                     SAM radius -- tune it (see `sweep.py --preset
                              sam_rho`) rather than trusting the 0.05 default

Note `--wise_gammas 0` is not zero-shot: the classifier head is trained from a
random init and is not interpolated, so gamma=0 is a linear probe on frozen
features.

# sweeps

    python sweep.py --preset sam_rho --seeds 0,1,2      # tune SAM's radius first
    python sweep.py --preset reg     --seeds 0,1,2      # cheap-regularizer baselines
    python sweep.py --preset main    --seeds 0,1,2 --best_rho <from sam_rho>
    python sweep.py --preset stack   --seeds 0,1,2 --best_rho <..> \
        --stack_c <from main> --stack_l2sp <from reg> --stack_lp_steps <from reg>
    python analyze.py --run_dir runs --eval_kind raw --baseline main_lora

Pick `--best_rho` and the `--stack_*` values on **val_acc**, never on `ood_acc` --
selecting on the OOD probe leaks the quantity being measured.

`main` asks whether curvature damping beats bare LoRA. `stack` asks the harder
question: whether it still adds anything once every arm carries the same cheap
regularizer. `random_prox` at matched damping rides along in both as the control
that isolates the *direction* rather than the shrinkage.

`analyze.py` reports the final-step value by default; `--select best` picks the
step with the highest OOD accuracy, which is OOD model selection and inflates
noisy arms most, so treat it as diagnostic only. `--baseline` gives per-seed
paired deltas, which is the comparison that matters given how large seed variance
is on a 384-example OOD probe.

# testing

    python smoke_test.py     # end-to-end, needs neither transformers nor datasets
    python hvp.py            # HVP / Rayleigh quotient vs a closed-form Hessian
    python ema.py            # EMA bias correction vs closed form
    python regularizers.py   # L2-SP Gram identity vs explicit ||sAB||_F^2
    python lora.py           # LoRA injection and trainable-parameter accounting

`smoke_test.py` drives the real `run_method` against a toy encoder, so the
training logic is covered without downloading BERT or SST-2.

# files

`pilot_convergence.py` — training runner
`sweep.py`, `analyze.py` — config grids and aggregation
`lora.py`, `model.py`, `data.py`, `paths.py` — model / data layer
`curvature_prox.py`, `random_prox.py`, `sam.py`, `curvature_filter.py` — methods
`tracker.py`, `subspace_tracker.py` — power-iteration curvature estimators
`hvp.py` — Hessian-vector products that reuse one forward pass
`ema.py`, `regularizers.py` — weight EMA, L2-SP penalty

# curvature cost

Curvature refreshes used to call `loss_fn` three times (update gradient,
eigenvector rotation, Rayleigh quotient). They now build one graph with
`create_graph=True` and reuse it, which is one forward per step instead of three
on refresh steps. Beyond the speedup this fixes a correctness wart: with dropout
active, three forwards meant `v`, `lambda_hat` and the corrected gradient were
each measured on a *different* stochastic loss surface. Pass `fused=False` to the
step constructors to recover the old behavior for comparison.
