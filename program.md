# autoresearch

This is an experiment to have the LLM do its own research on Apple Silicon.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar30`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main/master.
3. **Read the in-scope files**:
   - `README.md`
   - `prepare.py`
   - `train_mlx.py`
   - `program.md`
4. **Verify data exists**: check `~/.cache/autoresearch/` for data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: create `results.tsv` with the header row only.
6. **Confirm and go**: confirm the setup looks good, then start experimentation.

## Experimentation

Each experiment runs on an Apple Silicon Mac through **MLX**. The training script runs for a **fixed time budget of 5 minutes** by default, excluding startup overhead. Launch it as:

```bash
uv run train_mlx.py
```

For quick installation checks you may also use:

```bash
uv run train_mlx.py --time-budget 5
```

**What you CAN do:**
- Modify `train_mlx.py`. This is the main file the agent should tune and iterate on.

**What you CANNOT do:**
- Modify the evaluation semantics in `prepare.py`.
- Add new dependencies beyond `pyproject.toml`.
- Change the meaning of `val_bpb`.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, the optimizer, architecture, model size, batch size, and training loop details are all fair game as long as the script stays runnable and comparable inside this fork.

**Memory** is a soft constraint. Some increase is acceptable for real BPB gains, but the code should stay laptop-viable.

**Simplicity criterion**: all else being equal, simpler is better.

**The first run**: always establish the baseline first with the script as-is.

## Output format

When a run finishes it prints a summary like this:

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

Note that `peak_vram_mb` is a best-effort MLX peak-memory proxy retained for logging compatibility.

You can extract the core metrics from a log file:

```bash
grep "^val_bpb:\|^peak_vram_mb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated).

Header:

```text
commit	val_bpb	memory_gb	status	description
```

Columns:

1. short git commit hash
2. `val_bpb` achieved, or `0.000000` for crashes
3. peak memory in GB (`peak_vram_mb / 1024`), or `0.0` for crashes
4. `keep`, `discard`, or `crash`
5. short experiment description

## The experiment loop

LOOP FOREVER:

1. Look at the git state.
2. Tune `train_mlx.py`.
3. git commit
4. Run the experiment: `uv run train_mlx.py > run.log 2>&1`
5. Read the results: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
6. If grep is empty, inspect `tail -n 50 run.log`, fix easy issues, or skip the idea.
7. Record the results in `results.tsv` without committing it.
8. If `val_bpb` improved, keep the commit.
9. If not, revert to the previous good commit.

**Timeout**: if a run exceeds 10 minutes, kill it and treat it as a failure.

**Crashes**: fix obvious mistakes quickly, otherwise log and move on.

**NEVER STOP**: once the experiment loop begins, do not pause for permission between experiments.
