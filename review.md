# Code Review: Apple Silicon / MLX Migration

## Overview

Full platform migration from NVIDIA CUDA/Flash Attention 3 to Apple Silicon/MLX. Every file is touched: `train.py` shrinks to a 12-line shim, `train_mlx.py` is a new self-contained MLX training script, `prepare.py` gains a second evaluation backend, and docs are fully updated.

---

## Issues to Fix

### Issue 1 (High) — First-step compilation time billed against the training budget

**File:** `train_mlx.py` line ~271

`total_training_time += dt` is unconditional from step 0. The original CUDA loop skipped steps 0–9 to exclude JIT/compile warm-up. MLX also compiles on the first `mx.eval`, costing several seconds. This silently shortens the effective 5-minute budget and makes `training_seconds` incomparable to the documented intent of "excluding startup overhead."

**Fix:** Skip the first N steps (e.g. 10) from `total_training_time` accumulation. Still run those steps — just don't count their time against the budget.

---

### Issue 2 (High) — Loss tracking under gradient accumulation uses only the last micro-step

**File:** `train_mlx.py` inside the gradient accumulation loop (~line 254–261)

`train_loss_value` is overwritten on each micro-step, so the NaN guard and the smooth EMA both use only the *last* micro-step's loss, not the mean across all micro-steps. At the current default settings (`TOTAL_BATCH_SIZE=2**14`, `DEVICE_BATCH_SIZE=8`), `grad_accum_steps=2`, so half the gradient signal is invisible to diagnostics.

**Fix:** Accumulate loss values across micro-steps and compute their mean after the inner loop, then use that mean for NaN checking and the EMA.

---

### Issue 3 (Medium) — `resid_lambdas`/`x0_lambdas` LR divergence undocumented

**File:** `train_mlx.py` lines ~129–130, and `CLAUDE.md`

The original CUDA code used a dedicated `scalar_lr = 0.5` for `resid_lambdas` and `x0_lambdas`. In the MLX rewrite these use the global AdamW schedule — a deliberate simplification, but an undocumented divergence from the CUDA baseline that affects comparability.

**Fix:** Add a comment in `train_mlx.py` near the `resid_lambdas`/`x0_lambdas` definitions noting this divergence. Also add a note in `CLAUDE.md` under the Model section.

---

### Issue 4 (Low) — `requires-python` inconsistent with `.python-version`

**Files:** `pyproject.toml` and `.python-version`

`.python-version` pins 3.11 but `pyproject.toml` still declares `requires-python = ">=3.10"`. Anyone running on 3.10 gets a silent mismatch.

**Fix:** Bump `requires-python` in `pyproject.toml` to `">=3.11"`.

---

### Issue 5 (Low) — Attention mask re-computed on every forward pass

**File:** `train_mlx.py`, `causal_window_mask` function and `CausalSelfAttention.__call__`

`causal_window_mask` is called on every forward pass inside `CausalSelfAttention.__call__`. Because sequence length is fixed during training, the mask is identical on every step. Additionally, the window mask already encodes causality (`k_positions <= q_positions`), so adding the separate `causal` mask on top is redundant.

**Fix:** Pre-compute the mask once in `CausalSelfAttention.__init__` and store it as `self._mask`. Use `self._mask` in `__call__` instead of re-computing. Remove the redundant addition of the causal mask (the window mask already handles causality).

---

## Summary Table

| # | Priority | File | Description |
|---|---|---|---|
| 1 | High | `train_mlx.py` | Exclude warm-up steps from training budget |
| 2 | High | `train_mlx.py` | Average loss across gradient accumulation micro-steps |
| 3 | Medium | `train_mlx.py`, `CLAUDE.md` | Document resid_lambdas/x0_lambdas LR divergence |
| 4 | Low | `pyproject.toml` | Bump requires-python to >=3.11 |
| 5 | Low | `train_mlx.py` | Pre-compute attention mask in __init__ |
