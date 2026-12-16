# sudoku-rl

How model scale limits RL in transformers: learning Sudoku from reward alone (GRPO, Qwen base models).

## Setup

Tested on Linux, RTX 5080 (Blackwell, sm_120), driver 595, Python 3.12.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is missing
cd sudoku-rl
uv venv --python 3.12 .venv && source .venv/bin/activate
```

**Option A: exact pinned environment (recommended, identical for the whole team)**

```bash
uv pip install -r requirements.lock --torch-backend=cu128
```

**Option B: fresh install**

```bash
# vLLM: the default PyPI wheel is built for CUDA 13 (needs libcudart.so.13) and fails with our
# CUDA 12.8 torch. Use the cu129 release wheel; CUDA 12.x is minor-version compatible.
uv pip install "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.24.0/vllm-0.24.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" --torch-backend=cu128
uv pip install unsloth unsloth_zoo bitsandbytes trl pytest
uv pip freeze > requirements.lock   # record what you got
```

Check the GPU and run the tests:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
# expect: 2.11.0+cu128 12.8 NVIDIA GeForce RTX 5080
python -m pytest -q
```

Pinned versions: torch 2.11.0+cu128, vllm 0.24.0+cu129, unsloth 2026.11.7, trl 1.15.0, transformers 5.17.0, peft 0.22.0.

Harmless warnings: xformers does not match torch 2.11 (Unsloth uses PyTorch attention instead); vLLM's optional `deep_gemm` and torchao's mxfp8 kernels fail to load (unused).
`VLLM_USE_FLASHINFER_SAMPLER=0` is set in code: FlashInfer's JIT sampler cannot find a target arch here.

## Data

```bash
python -m src.sudoku            # writes data/test_set.jsonl: 200 puzzles x 6 levels, seed 1234
```

## Evaluation

```bash
python -m src.evaluate --model Qwen/Qwen3-0.6B-Base --run baseline_qwen3-0.6b
python -m src.evaluate --model Qwen/Qwen3-0.6B-Base --run <run> --lora results/<run>/checkpoint-<step>
```

Greedy decoding on all 6 levels. Appends one row per level to `results/<run>/eval.csv`
(run, model, checkpoint, level, solve_rate, cell_accuracy, format_rate, mean_length) and saves every
completion to `results/<run>/eval_completions_<checkpoint>.jsonl`.

## Training (GRPO + LoRA)

The GPU must be free: training uses all 16 GB (vLLM rollouts and the LoRA update share the card).

```bash
python -m src.train --config configs/qwen3-1.7b.yaml --dry_run      # check config + sample puzzles, no GPU
python -m src.train --config configs/qwen3-1.7b.yaml --max_steps 10 --run timing_1.7b   # timing test
python -m src.train --config configs/qwen3-1.7b.yaml                # full run (400 steps)
python -m src.train --config configs/qwen3-1.7b.yaml --resume       # after a crash
```

| Config | Question |
|---|---|
| `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b` | Scale: uniform mix of levels 1-6 |
| `qwen2.5-1.5b` | Comparison with TinyZero |
| `qwen3-1.7b-curriculum` | Adaptive curriculum vs `qwen3-1.7b` (same budget) |
| `qwen3-1.7b-transfer` | Train on 4x4 only (levels 1-4), test on 6x6 (levels 5-6) |

Shared settings are in `configs/default.yaml`: 64 completions per step (8 puzzles x 8), 400 steps,
LoRA r=32 on all linear layers, lr 1e-5, no KL term, reward weights format 0.2 / cell 1.0 / rules 0.5 / solve 2.0.
Training puzzles are generated on the fly and never overlap the test set.

Outputs in `results/<run>/`: `checkpoint-<step>/` every 50 steps (LoRA adapter), `train_log.jsonl`
(reward per component, `solve_L<k>` per level, completion length, grad norm, `step_time`, `curriculum_level`),
`train_completions.jsonl` (every completion of every 10th step, for trace analysis), `config.yaml`.

Evaluate the checkpoints:

```bash
for c in results/grpo_qwen3-1.7b/checkpoint-*; do
  python -m src.evaluate --model Qwen/Qwen3-1.7B-Base --run grpo_qwen3-1.7b --lora $c
done
```
