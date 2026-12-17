"""Greedy evaluation of a base model (optionally + LoRA checkpoint) on all test levels, with vLLM.

Writes one CSV row per level to results/<run>/eval.csv and all completions to
results/<run>/eval_completions_<checkpoint>.jsonl.
"""
import argparse
import csv
import os
from pathlib import Path

# FlashInfer's JIT sampler finds no target arch on this setup; vLLM's PyTorch sampler is fine (Unsloth does the same).
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from src.prompts import MAX_TOKENS, STOP, build_prompt
from src.rewards import score
from src.sudoku import load_jsonl, save_jsonl

FIELDS = ["run", "model", "checkpoint", "level", "solve_rate", "cell_accuracy", "format_rate", "mean_length"]


def summarise(rows: list[dict]) -> dict[int, dict]:
    """Per-level means over scored completion rows."""
    out = {}
    for level in sorted({r["level"] for r in rows}):
        rs = [r for r in rows if r["level"] == level]
        mean = lambda k: sum(r[k] for r in rs) / len(rs)
        out[level] = {"solve_rate": mean("solve"), "cell_accuracy": mean("cell_accuracy"),
                      "format_rate": mean("format"), "mean_length": mean("length")}
    return out


def generate(model: str, prompts: list[str], lora: str | None, max_tokens: int, gpu_mem: float) -> list[tuple[str, int, bool]]:
    """Greedy completions as (text, n_tokens, truncated at max_tokens)."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=model, dtype="bfloat16", max_model_len=max_tokens + 512, gpu_memory_utilization=gpu_mem,
              enable_lora=lora is not None, max_lora_rank=64, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=STOP, include_stop_str_in_output=True)
    req = LoRARequest("ckpt", 1, str(Path(lora).resolve())) if lora else None
    outs = llm.generate(prompts, sp, lora_request=req)
    return [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason == "length") for o in outs]


def evaluate(model: str, run: str, lora: str | None = None, test: str = "data/test_set.jsonl",
             max_tokens: int = MAX_TOKENS, gpu_mem: float = 0.85, out_dir: str = "results") -> dict[int, dict]:
    puzzles = load_jsonl(test)
    gens = generate(model, [build_prompt(p["puzzle"]) for p in puzzles], lora, max_tokens, gpu_mem)
    ckpt = Path(lora).name if lora else "base"
    rows = [{"id": p["id"], "level": p["level"], "completion": text, "length": n, "truncated": cut,
             **score(text, p["puzzle"], p["solution"])} for p, (text, n, cut) in zip(puzzles, gens)]
    d = Path(out_dir) / run
    save_jsonl(rows, d / f"eval_completions_{ckpt}.jsonl")
    summary = summarise(rows)
    new_rows = [{"run": run, "model": model, "checkpoint": ckpt, "level": level,
                 **{k: round(v, 4) for k, v in m.items()}} for level, m in summary.items()]
    write_csv(d / "eval.csv", new_rows, replace=(run, ckpt))
    return summary


def write_csv(path: Path, new_rows: list[dict], replace: tuple[str, str]) -> None:
    """Rewrite eval.csv atomically: old rows minus those of the same (run, checkpoint), plus new_rows.
    A crash leaves either the old or the new file, never a half-written row; re-evaluating replaces."""
    old = []
    if path.exists():
        with path.open(newline="") as f:
            old = [r for r in csv.DictReader(f)
                   if None not in r.values() and (r["run"], r["checkpoint"]) != replace]  # drops broken rows
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(old + new_rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--lora", default=None, help="path to a LoRA checkpoint directory")
    ap.add_argument("--test", default="data/test_set.jsonl")
    ap.add_argument("--max_tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    a = ap.parse_args()
    res = evaluate(a.model, a.run, a.lora, a.test, a.max_tokens, a.gpu_mem)
    for level, m in res.items():
        print(f"L{level}", {k: round(v, 3) for k, v in m.items()})
