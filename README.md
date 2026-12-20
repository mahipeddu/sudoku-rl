# sudoku-rl

**Learning Sudoku from Reward Alone: How Model Size Limits What Reinforcement Learning Can Teach a Small Transformer**

CentraleSupélec - Deep Learning Group Project

Mahardhi PEDDU, Prakriti GUPTA, Paul-Andreas LAIZE

Video: [link to recording](https://centralesupelec-my.sharepoint.com/:v:/g/personal/paul-andreas_laize_student-cs_fr/IQCQtpxr-EVfRa87wepoDu53AYuQ4RmIW5xT_Bly6C59MC4?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbEluZm8iOiJNeUZpbGVzTGlua0NvcHkifX0&e=Jiz5ah)

Train Qwen3 base models (0.6B, 1.7B, 4B) to solve 4×4 and 6×6 Sudoku with GRPO and LoRA. The only signal is a reward on the answer grid: no worked solutions and no supervised fine-tuning. We then also test the trained models on 9×9 grids they never saw.

![Solve rate vs difficulty](figures/01_solve_vs_difficulty.png)

## Results

Solve rate (%) on 200 test puzzles per level, greedy decoding, before RL and after 500 steps:

| Model | | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|--:|--:|--:|--:|--:|--:|
| 0.6B | base | 1 | 1 | 0 | 0 | 0 | 0 |
| | RL 500 | 100 | 100 | 88.5 | 38.5 | 63.5 | 3 |
| 1.7B | base | 21.5 | 19 | 12 | 2 | 4.5 | 1 |
| | RL 500 | 100 | 100 | 93 | 49.5 | 81 | 7 |
| 4B | base | 74 | 59.5 | 41 | 10 | 19.5 | 0.5 |
| | RL 500 | 93 | 98 | 89 | 63 | 71.5 | 17.5 |

9×9 transfer (never trained on): on L7 the 4B solves 67% after 500 steps, while the 1.7B solves 18.5% even after 1,000. No model solves L9.

- RL takes every size from near zero to reliable solving up to L5.
- Size matters on the hardest puzzles: the 4B leads on L6 and on 9×9.
- More training closes the gap on 4×4/6×6, but not on 9×9.
- Only the 4B kept writing out its reasoning; the 0.6B and 1.7B learned to go straight to the grid.

| Level | Grid | Blanks | | Level | Grid | Blanks |
|---|---|---|---|---|---|---|
| L1 | 4×4 | 1 | | L5 | 6×6 | 6 |
| L2 | 4×4 | 2 | | L6 | 6×6 | 12–18 |
| L3 | 4×4 | 4 | | L7 | 9×9 | 5 |
| L4 | 4×4 | 6–8 | | L8 / L9 | 9×9 | 20 / 40 |

## Reproduce the figures (no GPU)

Every metric behind the report is committed. This rebuilds all figures in `figures/` and `results/summary.json`:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install matplotlib numpy
python scripts/figures.py
```

## Repository map

| Path | Contents |
|---|---|
| `src/` | puzzle generator, rewards, prompts, GRPO training, evaluation, linear probes |
| `configs/` | one YAML per run, each overriding `default.yaml` |
| `data/` | fixed test sets: `test_set.jsonl` (L1–L6), `test_9x9.jsonl` (L7–L9) |
| `results/<run>/` | `eval.csv`, `train_log.jsonl`, `config.yaml` per run; `baselines.csv` for the untrained models |
| `results/extended_runs/` | 1,000-step runs (0.6B, 1.7B) and the 9×9 transfer results |
| `results/probes/` | linear probe accuracies |
| `scripts/` | figures, 9×9 extension |

## Trained adapter

The 4B LoRA adapter at step 500 is on the [v1.0-4b-lora release](https://github.com/mahipeddu/sudoku-rl/releases/tag/v1.0-4b-lora):

```bash
mkdir -p adapters && curl -sSL https://github.com/mahipeddu/sudoku-rl/releases/download/v1.0-4b-lora/qwen3-4b-sudoku-lora-step500.tar.gz | tar xz -C adapters
python -m src.evaluate --model Qwen/Qwen3-4B-Base --run grpo_qwen3-4b --lora adapters/qwen3-4b-sudoku-lora
```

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
uv pip install "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.24.0/vllm-0.24.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" --torch-backend=cu128
uv pip install unsloth unsloth_zoo bitsandbytes trl pytest
uv pip freeze > requirements.lock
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

```bash
python scripts/x9.py gen data/test_9x9.jsonl   # 9x9 set: 200 puzzles x L7-L9, seed 4321 (already committed)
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
python -m src.train --config configs/qwen3-1.7b.yaml --max_steps 300   # what we ran first
python -m src.train --config configs/qwen3-1.7b.yaml --max_steps 500 --resume   # continue to 500
```

| Config | Run folder | Question |
|---|---|---|
| `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b` | `grpo_qwen3-*` | Scale: uniform mix of levels 1-6 (500 steps) |
| `qwen2.5-1.5b` | `grpo_qwen2.5-1.5b` | Comparison with TinyZero (300 steps) |
| `qwen3-1.7b-curriculum` | `grpo_qwen3-1.7b-curriculum` | Adaptive curriculum vs `qwen3-1.7b` (300 steps) |
| `qwen3-1.7b-transfer` | `grpo_qwen3-1.7b-4x4only` | Train on 4x4 only (levels 1-4), test on 6x6 (300 steps) |

Shared settings are in `configs/default.yaml`: 64 completions per step (8 puzzles x 8), 400 steps by default (our runs set their own, see the table), LoRA r=32 on all linear layers, lr 1e-5, no KL term, reward weights format 0.2 / cell 1.0 / rules 0.5 / solve 2.0.

/!\ Training puzzles are generated on the fly and never overlap the test set.

Outputs in `results/<run>/`: `checkpoint-<step>/` every 50 steps (LoRA adapter), `train_log.jsonl` (reward per component, `solve_L<k>` per level, completion length, grad norm, `step_time`, `curriculum_level`), `train_completions.jsonl` (every completion of every 10th step, for trace analysis), `config.yaml`.

Evaluate the checkpoints:

```bash
for c in results/grpo_qwen3-1.7b/checkpoint-*; do
  python -m src.evaluate --model Qwen/Qwen3-1.7B-Base --run grpo_qwen3-1.7b --lora $c
done
```

## 9×9 transfer test

`scripts/x9.py` adds 9×9 grids to the generator and evaluator without touching `src/`. Run it from the repo root:

```bash
python scripts/x9.py eval --model Qwen/Qwen3-4B-Base --run x9_qwen3-4b \
    --lora adapters/qwen3-4b-sudoku-lora --test data/test_9x9.jsonl --max_tokens 2048
```

## Linear probes

```bash
python -m src.probe            # all models, base and trained -> results/probes/probes.csv
```
