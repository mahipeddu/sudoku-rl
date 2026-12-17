"""Progress of the overnight chain, in the terminal. Standard library only.

    python3 scripts/progress.py            # once
    python3 scripts/progress.py --watch    # refresh every 30 s (Ctrl+C to quit)
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Chain order (scripts/overnight.sh) and seconds per step: measured where tested, estimated otherwise.
RUNS = [
    ("grpo_qwen3-1.7b", "Qwen/Qwen3-1.7B-Base", 17),
    ("grpo_qwen3-0.6b", "Qwen/Qwen3-0.6B-Base", 10),
    ("grpo_qwen3-4b", "Qwen/Qwen3-4B-Base", 52),
    ("grpo_qwen3-1.7b-curriculum", "Qwen/Qwen3-1.7B-Base", 17),
    ("grpo_qwen3-1.7b-4x4only", "Qwen/Qwen3-1.7B-Base", 17),
    ("grpo_qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B", 17),
]
OVERHEAD = 6 * 60  # model load + final evaluation per run, seconds
BAR = 28


def read_jsonl(p: Path) -> list[dict]:
    rows = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # line being written right now
    return rows


def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [r for r in csv.DictReader(p.open()) if None not in r.values()]  # skip a half-written row


def max_steps(run: str) -> int:
    cfg = ROOT / "results" / run / "config.yaml"
    m = re.search(r"^\s*max_steps:\s*(\d+)", cfg.read_text(), re.M) if cfg.exists() else None
    return int(m.group(1)) if m else 300


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt_dur(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def bar(frac: float) -> str:
    n = int(round(BAR * min(max(frac, 0), 1)))
    return "█" * n + "░" * (BAR - n)


def sec_per_step(rows: list[dict]) -> float | None:
    """Wall-clock seconds per step over the last 20 steps of the latest (possibly resumed) segment."""
    seg = []
    for r in rows:
        if "wall_s" not in r or "reward" not in r:
            continue
        if seg and r["wall_s"] < seg[-1]["wall_s"]:
            seg = []  # a resume restarted the clock
        seg.append(r)
    seg = seg[-21:]
    if len(seg) < 2:
        return None
    return (seg[-1]["wall_s"] - seg[0]["wall_s"]) / max(seg[-1]["step"] - seg[0]["step"], 1)


def chain_log() -> str:
    p = ROOT / "logs" / "overnight.log"
    return p.read_text() if p.exists() else ""


def chain_running() -> bool:
    return subprocess.run(["pgrep", "-f", "scripts/overnight.sh"], capture_output=True).returncode == 0


def baseline(model: str) -> dict[str, float]:
    return {r["level"]: float(r["solve_rate"]) for r in read_csv(ROOT / "results" / "baselines.csv") if r["model"] == model}


def gpu() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        used, total, util = [x.strip() for x in out.split(",")]
        return f"GPU {int(used) / 1024:.1f}/{int(total) / 1024:.0f} GB, {util}% busy"
    except Exception:
        return "GPU ?"


def render() -> str:
    log, running = chain_log(), chain_running()
    now = datetime.now()
    m = re.search(r"training stops at (\w+ \d\d:\d\d)", log)
    out = [f"Sudoku-RL overnight   {now:%a %H:%M}   chain {'RUNNING' if running else 'not running'}"
           f"   deadline {m.group(1) if m else '?'}   {gpu()}", ""]
    remaining = 0.0
    for run, model, est in RUNS:
        d = ROOT / "results" / run
        rows = read_jsonl(d / "train_log.jsonl")
        steps = [r for r in rows if "reward" in r]
        total = max_steps(run)
        step = steps[-1]["step"] if steps else 0
        finished = bool(rows) and "train_runtime" in rows[-1]  # a resumed run appends new steps after it
        evals = read_csv(d / "eval.csv")
        evaluated = {r["checkpoint"] for r in evals}
        final_evaluated = f"checkpoint-{step}" in evaluated
        # Only the latest train event for this run counts: a re-run after a failure is not a failure.
        restart = log.rfind("chain start")  # events before the latest (re)start of the chain are history
        events = re.findall(rf"(train|skip) {re.escape(run)}(?: exit (\d+)|[ :(])", log[max(restart, 0):])
        last_event = events[-1] if events else None
        failed = bool(last_event and last_event[1] and last_event[1] not in ("0", "124"))
        skipped = bool(last_event and last_event[0] == "skip")
        sps = sec_per_step(rows) or est

        if failed:
            status = f"FAILED (see logs/{run}.train.log)"
        elif skipped:
            status = "skipped (deadline)"
        elif finished and final_evaluated:
            status = "done"
        elif finished:
            status = "evaluating" if running else "trained, not evaluated"
            remaining += 3 * 60 if running else 0
        elif steps and running:
            left = (total - step) * sps
            remaining += left + 3 * 60
            status = f"training  {sps:.0f} s/step  ~{fmt_dur(left)} left"
        elif steps:
            status = "stopped"
        else:
            status = "waiting"
            if running:
                remaining += total * est + OVERHEAD

        out.append(f"{run:28s} {bar(step / total)} {step:>4d}/{total}  {status}")
        if steps:
            last = steps[-10:]
            parts = [f"reward {mean(r['reward'] for r in last):.2f}",
                     f"format {mean(r.get('rewards/format/mean') for r in last):.2f}",
                     f"solve {mean(r.get('rewards/solve/mean') for r in last):.2f}",
                     f"len {mean(r.get('completions/mean_length') for r in last):.0f}"]
            if "curriculum" in run:
                parts.append(f"curriculum level {int(float(steps[-1].get('curriculum_level', 0)))}")
            out.append(f"{'':28s} last 10 steps: " + "  ".join(parts))
        if evals:
            ck = max(evaluated, key=lambda c: int(c.split("-")[-1]) if c.split("-")[-1].isdigit() else -1)
            base = baseline(model)
            cells = []
            for r in sorted((r for r in evals if r["checkpoint"] == ck), key=lambda r: int(r["level"])):
                b = base.get(r["level"])
                cells.append(f"L{r['level']} {b:.2f}→{float(r['solve_rate']):.2f}" if b is not None
                             else f"L{r['level']} {float(r['solve_rate']):.2f}")
            out.append(f"{'':28s} test solve rate (base→{ck}): " + "  ".join(cells))
        out.append("")
    if running:
        out.append(f"Whole chain: ~{fmt_dur(remaining)} left, done around {now + timedelta(seconds=remaining):%a %H:%M} "
                   f"(later runs use estimated speeds)")
    tail = [l for l in log.strip().splitlines()[-3:]]
    if tail:
        out += ["", "Latest events (logs/overnight.log):"] + [f"  {l}" for l in tail]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", nargs="?", const=30, type=int, metavar="SECONDS", help="refresh every N seconds")
    a = ap.parse_args()
    if not a.watch:
        print(render())
        sys.exit()
    try:
        while True:
            text = render()
            sys.stdout.write("\033[2J\033[H" + text + f"\n\nrefreshing every {a.watch} s, Ctrl+C to quit\n")
            sys.stdout.flush()
            time.sleep(a.watch)
    except KeyboardInterrupt:
        pass
