"""GRPO + LoRA training on Sudoku with Unsloth (vLLM rollouts), from reward alone.

    python -m src.train --config configs/qwen3-1.7b.yaml             # train
    python -m src.train --config configs/qwen3-1.7b.yaml --dry_run   # check config + data, no GPU
    python -m src.train --config configs/qwen3-1.7b.yaml --resume    # continue from the last checkpoint
    python -m src.train --config configs/qwen3-1.7b.yaml --max_steps 10 --run timing_1.7b   # timing test

Writes to results/<run>/: checkpoint-<step>/ (LoRA adapter, loadable by src.evaluate --lora),
config.yaml (resolved config), train_log.jsonl (every logged metric + wall time),
train_completions.jsonl (all completions of every `dump_every`-th step) and curriculum.json.
"""
import argparse
import copy
import json
import os
import re
import time
from pathlib import Path

import yaml

# Must be set before vLLM / Unsloth are imported.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # FlashInfer's JIT sampler finds no target arch here
os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")  # vLLM frees its KV cache during the backward pass

from src.curriculum import Curriculum, PuzzleStream
from src.prompts import MAX_TOKENS, STOP
from src.rewards import COMPONENTS, REWARD_FUNCS, score
from src.sudoku import load_jsonl

PROMPT_ROOM = 512  # max_seq_length = MAX_TOKENS + PROMPT_ROOM, same as src.evaluate's max_model_len


# ---------------------------------------------------------------- config

def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    """YAML config; a `base: <file>` key (relative to this file) is loaded first and overridden."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _merge(load_config(path.parent / base), cfg)
    return cfg


def check_config(cfg: dict) -> None:
    for k in ("run", "model"):
        if not cfg.get(k):
            raise ValueError(f"config needs `{k}`")
    if set(cfg["rewards"]) != set(COMPONENTS):
        raise ValueError(f"rewards must have exactly the keys {COMPONENTS}, got {sorted(cfg['rewards'])}")
    g = cfg["grpo"]
    batch = g["per_device_train_batch_size"] * g["gradient_accumulation_steps"]
    if batch % g["num_generations"]:
        raise ValueError(f"per_device_train_batch_size * gradient_accumulation_steps ({batch}) "
                         f"must be a multiple of num_generations ({g['num_generations']})")
    if cfg["lora"]["r"] > 64:
        raise ValueError("lora.r must be <= 64 (src.evaluate serves adapters with max_lora_rank=64)")
    for k in ("output_dir", "max_completion_length", "reward_weights", "generation_kwargs", "seed",
              "remove_unused_columns", "dataloader_num_workers"):
        if k in g:
            raise ValueError(f"grpo.{k} is set by train.py; remove it from the config")


def prompts_per_step(cfg: dict) -> int:
    g = cfg["grpo"]
    return g["per_device_train_batch_size"] * g["gradient_accumulation_steps"] // g["num_generations"]


# ---------------------------------------------------------------- data, rewards, logging

def build_data(cfg: dict) -> tuple[Curriculum, PuzzleStream]:
    d = cfg["data"]
    test = Path(d["test_set"])
    if not test.exists():
        raise FileNotFoundError(f"{test} missing; run `python -m src.sudoku` first")
    exclude = {r["hash"] for r in load_jsonl(test)}
    cur = Curriculum(d["levels"], d["curriculum"], d["threshold"], d["window"], d["review"], seed=cfg["seed"])
    return cur, PuzzleStream(cur, seed=cfg["seed"] + 1, exclude=exclude)


def make_solve_reward(cur: Curriculum, dump_path: Path, dump_every: int):
    """The `solve` reward, which also feeds the curriculum, logs solve rate per level and the curriculum
    level, and saves every completion of every `dump_every`-th step (for length / self-check analysis)."""

    def solve(completions, puzzle, solution, level, trainer_state=None, log_metric=None, **_):
        parts = [score(c, p, s) for c, p, s in zip(completions, puzzle, solution)]
        solved = [x["solve"] for x in parts]
        step = trainer_state.global_step if trainer_state is not None else None
        promoted = cur.update(level, solved, step)
        if promoted:
            print(f"[curriculum] step {step}: moving up to level {cur.level}", flush=True)
        if log_metric is not None:
            for lv in sorted(set(level)):
                vals = [s for s, l in zip(solved, level) if l == lv]
                log_metric(f"solve_L{lv}", sum(vals) / len(vals))
            log_metric("curriculum_level", cur.level)
        if dump_every and step is not None and step % dump_every == 0:
            with dump_path.open("a") as f:
                for i, (c, p, lv, x) in enumerate(zip(completions, puzzle, level, parts)):
                    f.write(json.dumps({"step": step, "i": i, "level": lv, "puzzle": p, "completion": c, **x}) + "\n")
        return solved

    return solve


def make_callback(out: Path, cur: Curriculum):
    from transformers import TrainerCallback

    class Logger(TrainerCallback):
        """Appends every log dict (with wall time) to train_log.jsonl; saves curriculum state with checkpoints."""

        def __init__(self):
            self.t0 = time.time()

        def on_log(self, args, state, control, logs=None, **kw):
            row = {"step": state.global_step, "wall_s": round(time.time() - self.t0, 1), **(logs or {})}
            with (out / "train_log.jsonl").open("a") as f:
                f.write(json.dumps(row, default=float) + "\n")

        def on_save(self, args, state, control, **kw):
            # Written last, so its presence marks the checkpoint as complete (see is_complete).
            ckpt = out / f"checkpoint-{state.global_step}"
            ckpt.mkdir(parents=True, exist_ok=True)
            write_atomic(ckpt / "curriculum.json", json.dumps(cur.state_dict()))

        def on_train_end(self, args, state, control, **kw):
            write_atomic(out / "curriculum.json", json.dumps(
                {"final_level": cur.level, "promotions": cur.promotions}, indent=1))

    return Logger()


CKPT_FILES = ("adapter_model.safetensors", "optimizer.pt", "trainer_state.json", "curriculum.json")


def is_complete(ckpt: Path) -> bool:
    """Trainer writes model, optimizer, rng, trainer_state.json in that order, then our callback writes
    curriculum.json; a power cut mid-save leaves some of these missing or empty."""
    return all((ckpt / f).is_file() and (ckpt / f).stat().st_size > 0 for f in CKPT_FILES)


def last_checkpoint(out: Path) -> Path | None:
    """Latest complete checkpoint-<step> in `out`."""
    ckpts = [p for p in out.glob("checkpoint-*") if re.fullmatch(r"checkpoint-\d+", p.name) and is_complete(p)]
    return max(ckpts, key=lambda p: int(p.name.split("-")[1]), default=None)


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def trim_jsonl(path: Path, max_step: int) -> None:
    """Keep rows with step <= max_step (drops steps redone after a resume, and a half-written last line)."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("step", 0) <= max_step:
            keep.append(line + "\n")
    write_atomic(path, "".join(keep))


LOGS = ("train_log.jsonl", "train_completions.jsonl")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry_run", action="store_true", help="check config and data only (no GPU, no model)")
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in results/<run>")
    ap.add_argument("--max_steps", type=int, default=None, help="override grpo.max_steps (e.g. a timing test)")
    ap.add_argument("--run", default=None, help="override the run name (e.g. a timing test)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.max_steps is not None:
        cfg["grpo"]["max_steps"] = a.max_steps
    if a.run is not None:
        cfg["run"] = a.run
    check_config(cfg)
    out = Path(cfg.get("out_dir", "results")) / cfg["run"]
    cur, stream = build_data(cfg)
    max_steps = cfg["grpo"]["max_steps"]
    n_prompts = prompts_per_step(cfg)
    # One row per prompt the run will ever see (x2 margin; a dataloader epoch must not end before max_steps).
    dataset = stream.dataset(2 * max_steps * n_prompts)

    if a.dry_run:
        print(yaml.safe_dump(cfg, sort_keys=False))
        print(f"{n_prompts} prompts x {cfg['grpo']['num_generations']} completions per step, {max_steps} steps")
        for i in range(3):
            row = dataset[i]
            print(f"--- sample {i}: level {row['level']}\n{row['prompt']}")
        return

    ckpt = last_checkpoint(out) if a.resume else None
    if a.resume and ckpt is None:
        print(f"--resume: no complete checkpoint in {out}, starting from step 0", flush=True)
    if not a.resume and last_checkpoint(out) is not None:
        raise FileExistsError(f"{out} already has checkpoints; use --resume or a new run name")
    out.mkdir(parents=True, exist_ok=True)
    if ckpt is not None:
        step = int(ckpt.name.split("-")[1])
        print(f"resuming from {ckpt}", flush=True)
        cur.load_state_dict(json.loads((ckpt / "curriculum.json").read_text()))
        for name in LOGS:  # steps after the checkpoint will be redone
            trim_jsonl(out / name, step)
    else:  # fresh start: keep logs of an earlier failed attempt, but out of the way
        for name in LOGS:
            if (out / name).exists():
                (out / name).rename(out / f"{name}.old-{int(time.time())}")
    write_atomic(out / "config.yaml", yaml.safe_dump(cfg, sort_keys=False))

    # Unsloth must be imported before trl / transformers / peft so its patches apply.
    from unsloth import FastLanguageModel
    from trl import GRPOConfig, GRPOTrainer

    lora = cfg["lora"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"],
        max_seq_length=MAX_TOKENS + PROMPT_ROOM,
        load_in_4bit=False,
        load_in_16bit=True,           # bf16 LoRA: same weights src.evaluate serves with vLLM
        fast_inference=True,          # vLLM rollouts, sharing weights with the trained model
        max_lora_rank=lora["r"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        use_exact_model_name=True,    # do not swap in an unsloth/ mirror of the checkpoint
        random_state=cfg["seed"],
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"],
        use_gradient_checkpointing="unsloth",
        random_state=cfg["seed"],
    )

    args = GRPOConfig(
        output_dir=str(out),
        max_completion_length=MAX_TOKENS,
        generation_kwargs={"stop": STOP, "include_stop_str_in_output": True},  # same stopping as src.evaluate
        reward_weights=[float(cfg["rewards"][k]) for k in COMPONENTS],
        remove_unused_columns=False,   # puzzle / solution / level must reach the reward functions
        dataloader_num_workers=0,      # the puzzle cache and curriculum live in this process
        seed=cfg["seed"],
        **cfg["grpo"],
    )
    reward_funcs = [f for f in REWARD_FUNCS if f.__name__ != "solve"]
    reward_funcs.append(make_solve_reward(cur, out / "train_completions.jsonl", cfg["dump_every"]))
    assert [f.__name__ for f in reward_funcs] == ["format", "cell_accuracy", "rules", "solve"] == list(COMPONENTS)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=dataset,
        callbacks=[make_callback(out, cur)],
    )
    trainer.train(resume_from_checkpoint=str(ckpt) if ckpt else None)
    trainer.save_model(str(out / f"checkpoint-{trainer.state.global_step}"))  # adapter at the final step


if __name__ == "__main__":
    main()
