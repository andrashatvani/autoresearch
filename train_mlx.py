"""
Autoresearch pretraining script for Apple Silicon using MLX.
Usage: uv run train_mlx.py
"""

import argparse
import gc
import math
import os
import time
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map

from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, evaluate_bpb, make_dataloader


@dataclass
class GPTConfig:
    sequence_len: int = 512
    vocab_size: int = 8192
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 4
    n_embd: int = 256
    window_pattern: str = "L"


def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2


def causal_window_mask(length, window_size):
    causal = nn.MultiHeadAttention.create_additive_causal_mask(length).astype(mx.float32)
    if window_size is None or window_size >= length:
        return causal
    q_positions = mx.arange(length)[:, None]
    k_positions = mx.arange(length)[None, :]
    allowed = (k_positions <= q_positions) & (k_positions > (q_positions - window_size - 1))
    zeros = mx.zeros((length, length), dtype=mx.float32)
    neg_inf = mx.full((length, length), -1e9, dtype=mx.float32)
    window = mx.where(allowed, zeros, neg_inf)
    return window


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def __call__(self, x):
        x = self.c_fc(x)
        x = nn.relu(x)
        x = x * x
        return self.c_proj(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.window_pattern = config.window_pattern.upper()
        self.layer_idx = layer_idx
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = min(32, self.n_embd)
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None
        self.rope = nn.RoPE(self.head_dim, traditional=True)
        seq_len = config.sequence_len
        self._mask = causal_window_mask(seq_len, self._window_size(seq_len))

    def _window_size(self, seq_len):
        pattern = self.window_pattern
        char = pattern[self.layer_idx % len(pattern)]
        if char == "L":
            return seq_len
        return max(1, seq_len // 2)

    def __call__(self, x, ve):
        batch_size, seq_len, _ = x.shape
        q = self.c_q(x).reshape(batch_size, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = self.c_k(x).reshape(batch_size, seq_len, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
        v = self.c_v(x).reshape(batch_size, seq_len, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)

        if ve is not None:
            ve = ve.reshape(batch_size, seq_len, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
            ve_gate = self.ve_gate
            assert ve_gate is not None
            gate = 2.0 * mx.sigmoid(ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.transpose(0, 2, 1)[..., None] * ve

        q = self.rope(q, offset=0)
        k = self.rope(k, offset=0)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask=self._mask)
        y = y.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.n_embd)
        return self.c_proj(y)


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn_norm = nn.RMSNorm(config.n_embd)
        self.mlp_norm = nn.RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def __call__(self, x, ve):
        x = x + self.attn(self.attn_norm(x), ve)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.input_norm = nn.RMSNorm(config.n_embd)
        self.blocks = [Block(config, i) for i in range(config.n_layer)]
        self.final_norm = nn.RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # NOTE: divergence from CUDA baseline — the original CUDA code trained
        # resid_lambdas and x0_lambdas with a dedicated scalar_lr=0.5, keeping
        # these scalars on a slower, separate learning-rate schedule. Here they
        # use the global AdamW schedule (LEARNING_RATE) along with all other
        # parameters. This is a deliberate simplification in the MLX port, but
        # it is a known divergence that may affect comparability with CUDA runs.
        self.resid_lambdas = mx.ones((config.n_layer,), dtype=mx.float32)
        self.x0_lambdas = mx.full((config.n_layer,), 0.1, dtype=mx.float32)
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = [
            nn.Embedding(config.vocab_size, kv_dim) if has_ve(i, config.n_layer) else None
            for i in range(config.n_layer)
        ]

    def __call__(self, idx, targets=None, reduction="mean"):
        x = self.wte(idx)
        x = self.input_norm(x)
        x0 = x
        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve_embed = self.value_embeds[i]
            ve = ve_embed(idx) if ve_embed is not None else None  # type: ignore[reportOptionalCall]
            x = block(x, ve)
        x = self.final_norm(x)
        logits = self.lm_head(x).astype(mx.float32)
        softcap = 15.0
        logits = softcap * mx.tanh(logits / softcap)
        if targets is None:
            return logits

        losses = nn.losses.cross_entropy(logits, targets, reduction="none")
        if reduction == "mean":
            return losses.mean()
        if reduction == "sum":
            return losses.sum()
        if reduction == "none":
            return losses
        raise ValueError(f"Unsupported reduction: {reduction}")


# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly)
# ---------------------------------------------------------------------------

ASPECT_RATIO = 64
HEAD_DIM = 64
WINDOW_PATTERN = "L"

TOTAL_BATCH_SIZE = 2**14
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.05
ADAM_BETAS = (0.9, 0.95)

DEPTH = 4
DEVICE_BATCH_SIZE = 8


def build_model_config(depth, vocab_size):
    base_dim = depth * ASPECT_RATIO
    model_dim = max(HEAD_DIM, ((base_dim + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM)
    num_heads = max(1, model_dim // HEAD_DIM)
    return GPTConfig(
        sequence_len=MAX_SEQ_LEN,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=WINDOW_PATTERN,
    )


def count_parameters(model):
    return sum(value.size for _, value in tree_flatten(model.parameters()))


def numpy_batch(batch):
    return batch.numpy().astype(np.int32, copy=False)


def main():
    parser = argparse.ArgumentParser(description="Autoresearch training on Apple Silicon with MLX")
    parser.add_argument("--time-budget", type=int, default=int(os.environ.get("AUTORESEARCH_TIME_BUDGET", TIME_BUDGET)))
    args = parser.parse_args()

    t_start = time.time()
    gc.collect()
    mx.random.seed(42)
    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    print(f"Vocab size: {vocab_size:,}")

    config = build_model_config(DEPTH, vocab_size)
    print(f"Model config: {asdict(config)}")

    model = GPT(config)
    optimizer = optim.AdamW(
        learning_rate=LEARNING_RATE,
        betas=list(ADAM_BETAS),
        weight_decay=WEIGHT_DECAY,
    )
    mx.eval(model.parameters())

    num_params = count_parameters(model)
    print(f"Number of parameters: {num_params:,}")

    tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
    assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
    grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd
    print(f"Time budget: {args.time_budget}s")
    print(f"Gradient accumulation steps: {grad_accum_steps}")

    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")

    def loss_fn(model, x, y):
        return model(x, y, reduction="mean")

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    total_training_time = 0.0
    smooth_train_loss = 0.0
    total_step_ms = 0.0
    step = 0
    mx.reset_peak_memory()

    epoch = 1
    while True:
        t0 = time.time()
        grads_acc = None
        micro_losses = []

        for _ in range(grad_accum_steps):
            x_cpu, y_cpu, epoch = next(train_loader)
            x = mx.array(numpy_batch(x_cpu))
            y = mx.array(numpy_batch(y_cpu))
            loss, grads = loss_and_grad_fn(model, x, y)
            mx.eval(loss)
            micro_losses.append(float(loss.item()))
            grads_acc = grads if grads_acc is None else tree_map(lambda a, b: a + b, grads_acc, grads)

        train_loss_value = sum(micro_losses) / len(micro_losses)

        grads_acc = tree_map(lambda g: g / grad_accum_steps, grads_acc)
        optimizer.update(model, grads_acc)
        mx.eval(model.parameters(), optimizer.state)
        mx.synchronize()
        t1 = time.time()

        dt = t1 - t0
        # Skip the first 10 steps from the budget: MLX compiles on the first
        # mx.eval call, adding several seconds of one-time overhead that would
        # otherwise silently shorten the effective training window.
        if step >= 10:
            total_training_time += dt
        total_step_ms += dt * 1000.0

        if math.isnan(train_loss_value) or train_loss_value > 100:
            print("FAIL")
            raise SystemExit(1)

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_value
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
        pct_done = 100 * min(total_training_time / args.time_budget, 1.0)
        tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
        remaining = max(0, args.time_budget - total_training_time)

        print(
            f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | "
            f"dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | epoch: {epoch} | remaining: {remaining:.0f}s    ",
            end="",
            flush=True,
        )

        if step == 0:
            gc.freeze()
            gc.disable()
        elif (step + 1) % 5000 == 0:
            gc.collect()

        step += 1
        if total_training_time >= args.time_budget:
            break

    print()

    total_tokens = step * TOTAL_BATCH_SIZE
    avg_step_ms = total_step_ms / max(step, 1)
    tokens_per_second = total_tokens / max(total_training_time, 1e-8)

    val_bpb = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE, backend="mlx")
    peak_memory_mb = mx.get_peak_memory() / 1024 / 1024
    t_end = time.time()

    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_memory_mb:.1f}")
    print(f"tokens_per_second:{tokens_per_second:.1f}")
    print(f"avg_step_ms:      {avg_step_ms:.1f}")
    print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {num_params / 1e6:.1f}")
    print(f"depth:            {DEPTH}")


if __name__ == "__main__":
    main()
