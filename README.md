# autoresearch

![teaser](progress.png)

*One day, frontier AI research used to be done by meat computers in between eating, sleeping, having other fun, and synchronizing once in a while using sound wave interconnect in the ritual of "group meeting". That era is long gone. Research is now entirely the domain of autonomous swarms of AI agents running across compute cluster megastructures in the skies. The agents claim that we are now in the 10,205th generation of the code base, in any case no one could tell if that's right or wrong as the "code" is now a self-modifying binary that has grown beyond human comprehension. This repo is the story of how it all began. -@karpathy, March 2026*.

The idea: give an AI agent a small but real LLM training setup and let it experiment autonomously overnight. It modifies the code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats. You wake up in the morning to a log of experiments and (hopefully) a better model.

This fork transforms the original CUDA-only setup into an **Apple Silicon MLX tool**. The research protocol stays the same: fixed wall-clock budget, `val_bpb` as the metric, and a small editable training script. The implementation is now Mac-first and optimized for `arm64` macOS instead of NVIDIA GPUs.

## How it works

The repo now has a small backend-aware layout:

- **`prepare.py`** — fixed constants, one-time data prep, tokenizer, backend-neutral dataloader, and shared BPB evaluation logic.
- **`train_mlx.py`** — the Apple Silicon MLX training script. This is the main file the agent should modify.
- **`train.py`** — compatibility shim that forwards to `train_mlx.py`.
- **`program.md`** — baseline instructions for one agent.

By design, training still runs for a **fixed 5-minute time budget** by default. The metric is still **val_bpb** (validation bits per byte) so experiment quality remains comparable within this Mac-first fork.

## Quick start

**Requirements:** Apple Silicon Mac (`arm64`), Python 3.10+, [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Download data and train tokenizer (one-time)
uv run prepare.py

# 3. Run one training experiment on MLX
uv run train_mlx.py

# 4. Legacy compatibility entrypoint
uv run train.py
```

If you want a shorter smoke run while validating the install:

```bash
uv run train_mlx.py --time-budget 5
```

## Project structure

```text
prepare.py      — constants, data prep, tokenizer, dataloader, evaluation
train_mlx.py    — MLX model, optimizer, training loop
train.py        — compatibility wrapper to train_mlx.py
program.md      — agent instructions
pyproject.toml  — dependencies
```

## Design choices

- **Mac-first MLX rewrite.** This is intentionally not a thin CUDA-to-MPS patch.
- **Fixed time budget.** Training still uses a wall-clock budget so the overnight research loop remains intact.
- **Shared evaluation harness.** `prepare.py` still defines the BPB metric and dataloading behavior, with backend-specific execution handled at runtime.
- **Smaller defaults for laptops.** The baseline now uses a shorter context length, smaller model depth, smaller batches, and a full causal attention pattern by default.

## Platform support

This fork targets **Apple Silicon**. The original CUDA-specific implementation relied on:

- `kernels` / Flash Attention 3
- CUDA-only device selection
- CUDA memory reporting
- fused `torch.compile` optimizer kernels
- pinned-memory host-to-device transfer logic

Those assumptions are gone from the default path. The training entrypoint now uses **MLX** and reports throughput plus best-effort unified-memory peak usage through the existing `peak_vram_mb` summary field for compatibility with the experiment logs.

## Mac tuning defaults

The current baseline is intentionally smaller than the original H100-oriented setup:

1. `MAX_SEQ_LEN` defaults to `512`.
2. `EVAL_TOKENS` is reduced for faster laptop evaluation.
3. `DEPTH` defaults to `4`.
4. `WINDOW_PATTERN` defaults to `"L"`.
5. `TOTAL_BATCH_SIZE` and `DEVICE_BATCH_SIZE` are tuned down for Apple Silicon.

These are only starting points. The whole point of the tool is still to let the agent search this space autonomously.

## Output format

The training summary remains grep-friendly:

```text
---
val_bpb:          1.234567
training_seconds: 300.0
total_seconds:    315.2
peak_vram_mb:     8192.0
tokens_per_second:12345.6
avg_step_ms:      412.3
total_tokens_M:   4.2
num_steps:        256
num_params_M:     3.5
depth:            4
```

`peak_vram_mb` is now a best-effort proxy based on MLX peak memory rather than CUDA VRAM telemetry.

## License

MIT
