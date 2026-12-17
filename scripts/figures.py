"""All report figures (PNG + PDF in figures/) and the numbers behind them (results/summary.json).

    .venv/bin/python scripts/figures.py

Figures whose data is not there yet (probes, 2048-token evaluation) are skipped with a note.
Colours: model size is ordinal -> one blue ramp, light (small) to dark (large); unordered runs use
the first three categorical slots of the dataviz reference palette (blue, orange, aqua), which are
validated as colour-blind safe together. Base models are dashed, RL-trained models solid.
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.prompts import parse_answer  # noqa: E402

OUT = ROOT / "figures"
RES = ROOT / "results"

# ---------------------------------------------------------------- style
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SIZE_COLOR = {"0.6B": "#84b9f3", "1.7B": "#257de0", "4B": "#0e3d7e"}  # ordinal blue ramp 250/450/700
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3
BASE_GRAY = "#b3b3b3"
SEQ = LinearSegmentedColormap.from_list(
    # starts at a very pale blue, not white: a 0% cell must not look like a missing one
    "seq_blue", ["#eaf2fc", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
LEVELS = [1, 2, 3, 4, 5, 6]
LEVEL_LABEL = {1: "L1\n4×4, 1", 2: "L2\n4×4, 2", 3: "L3\n4×4, 4", 4: "L4\n4×4, 6–8", 5: "L5\n6×6, 6", 6: "L6\n6×6, 12–18"}
LEVEL_SHORT = {1: "L1", 2: "L2", 3: "L3", 4: "L4", 5: "L5", 6: "L6"}
SIZES = {  # label -> (base model id, baseline run, RL run)
    "0.6B": ("Qwen/Qwen3-0.6B-Base", "baseline_qwen3-0.6b", "grpo_qwen3-0.6b"),
    "1.7B": ("Qwen/Qwen3-1.7B-Base", "baseline_qwen3-1.7b", "grpo_qwen3-1.7b"),
    "4B": ("Qwen/Qwen3-4B-Base", "baseline_qwen3-4b", "grpo_qwen3-4b"),
}
PARAMS = {"0.6B": 0.6, "1.7B": 1.7, "4B": 4.0}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 100,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
    "lines.linewidth": 2.0, "lines.markersize": 6,
})
SUMMARY: dict = {}


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", f"figures/{name}.png")


def pct(ax, axis="y"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def grid_split(ax, y=1.0):
    """Vertical rule between the 4×4 levels and the 6×6 levels."""
    ax.axvline(4.5, color=INK2, lw=0.8, zorder=0)
    ax.text(2.5, y, "4×4 grids", ha="center", va="bottom", color=INK2, fontsize=9)
    ax.text(5.5, y, "6×6 grids", ha="center", va="bottom", color=INK2, fontsize=9)


# ---------------------------------------------------------------- data
def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [r for r in csv.DictReader(p.open()) if None not in r.values()]


def evals(run: str) -> dict[str, dict[int, dict]]:
    """checkpoint -> level -> metrics (floats)."""
    out: dict = {}
    for r in read_csv(RES / run / "eval.csv"):
        out.setdefault(r["checkpoint"], {})[int(r["level"])] = {
            k: float(r[k]) for k in ("solve_rate", "cell_accuracy", "format_rate", "mean_length")}
    return out


def step_of(ckpt: str) -> int:
    return 0 if ckpt == "base" else int(ckpt.split("-")[1])


def curve(run: str, baseline: str) -> tuple[list[int], dict[int, list[float]]]:
    """Steps (0 = base model) and per-level solve rates along training."""
    e = evals(run)
    e["base"] = evals(baseline)["base"]
    steps = sorted(e, key=step_of)
    return [step_of(s) for s in steps], {lv: [e[s][lv]["solve_rate"] for s in steps] for lv in LEVELS}


def train_log(run: str) -> list[dict]:
    rows = []
    p = RES / run / "train_log.jsonl"
    for line in p.read_text().splitlines() if p.exists() else []:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "reward" in r:
            rows.append(r)
    by_step = {r["step"]: r for r in rows}  # keep the last row per step (a resume may repeat steps)
    return [by_step[s] for s in sorted(by_step)]


def ema(x, alpha=0.1):
    out, m = [], None
    for v in x:  # NaN (metric not logged that step) keeps the previous value
        if not np.isnan(v):
            m = v if m is None else alpha * v + (1 - alpha) * m
        out.append(np.nan if m is None else m)
    return np.array(out)


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


# ---------------------------------------------------------------- figures
def fig_main():
    """Solve rate vs difficulty, one line per model size, before and after RL (step 500)."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    SUMMARY["main"] = {}
    for size, (_, base, run) in SIZES.items():
        b = evals(base)["base"]
        t = evals(run)["checkpoint-500"]
        c = SIZE_COLOR[size]
        ax.plot(LEVELS, [b[lv]["solve_rate"] for lv in LEVELS], ls=(0, (4, 3)), lw=1.6, color=c,
                marker="o", mfc="white", mec=c, mew=1.6)
        ax.plot(LEVELS, [t[lv]["solve_rate"] for lv in LEVELS], color=c, lw=2.4, marker="o", mec="white", mew=1.2, ms=8)
        SUMMARY["main"][size] = {"base": {lv: b[lv]["solve_rate"] for lv in LEVELS},
                                 "rl_500": {lv: t[lv]["solve_rate"] for lv in LEVELS}}
    ax.set_xticks(LEVELS, [LEVEL_LABEL[lv] for lv in LEVELS])
    ax.set_ylim(-0.02, 1.08)
    pct(ax)
    grid_split(ax, 1.03)
    ax.set_ylabel("Puzzles solved (held-out test set)")
    ax.set_xlabel("Difficulty level (grid, blank cells)")
    ax.set_title("RL raises the solve rate at every size; size decides the hard levels", loc="left")
    handles = [Line2D([], [], color=SIZE_COLOR[s], lw=2.4, marker="o", label=f"Qwen3-{s}") for s in SIZES]
    handles += [Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 3)), marker="o", mfc="white", label="before RL (base)"),
                Line2D([], [], color=INK2, lw=2.4, marker="o", label="after RL (500 steps)")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), ncol=1)
    save(fig, "01_solve_vs_difficulty")


def fig_gain_3d():
    """3D bars: base solve rate (gray) plus the gain from RL (size colour), level × model size."""
    fig = plt.figure(figsize=(9, 6.6))
    ax = fig.add_subplot(projection="3d")
    w = 0.5

    def faces(hex_color):
        """Per-face colours (bottom, top, front, back, left, right): a mild fixed shading that keeps the hue."""
        rgb = np.array(matplotlib.colors.to_rgb(hex_color))
        light, dark = rgb + (1 - rgb) * 0.25, rgb * 0.82
        return [rgb, light, rgb, rgb, dark, dark]

    for j, (size, (_, base, run)) in enumerate(reversed(list(SIZES.items()))):  # 4B at the back
        b = evals(base)["base"]
        t = evals(run)["checkpoint-500"]
        for lv in LEVELS:
            x, y = lv - w / 2, j - w / 2
            z0 = b[lv]["solve_rate"]
            gain = max(t[lv]["solve_rate"] - z0, 0)
            if z0 > 0.005:
                ax.bar3d(x, y, 0, w, w, z0, color=faces(BASE_GRAY), edgecolor="white", linewidth=0.5, shade=False)
            ax.bar3d(x, y, z0, w, w, gain, color=faces(SIZE_COLOR[size]), edgecolor="white", linewidth=0.5, shade=False)
    ax.set_xticks(LEVELS, [LEVEL_SHORT[lv] for lv in LEVELS])
    ax.set_yticks(range(3), [f"Qwen3-{s}" for s in reversed(list(SIZES))])
    ax.set_zlim(0, 1)
    ax.set_zticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Difficulty level", labelpad=8)
    ax.set_zlabel("Solve rate", labelpad=6)
    ax.view_init(elev=26, azim=-62)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0))
        a.pane.set_edgecolor(GRID)
    fig.suptitle("Where RL helps: base solve rate (gray) plus the gain from RL (blue)", x=0.02, ha="left",
                 fontweight="bold", fontsize=12, y=0.93)
    fig.legend(handles=[Patch(color=BASE_GRAY, label="before RL")] +
               [Patch(color=SIZE_COLOR[s], label=f"gain, Qwen3-{s}") for s in SIZES],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.04))
    save(fig, "02_rl_gain_3d")


def fig_learning_curves():
    """Mean solve rate over training, all levels and the hard levels (L4–L6)."""
    runs = {f"Qwen3-{s}": (SIZES[s][2], SIZES[s][1], SIZE_COLOR[s], "-") for s in SIZES}
    runs["Qwen2.5-1.5B"] = ("grpo_qwen2.5-1.5b", "baseline_qwen2.5-1.5b", ORANGE, "-")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    SUMMARY["curves"] = {}
    for label, (run, base, color, ls) in runs.items():
        steps, per = curve(run, base)
        allm = np.mean([per[lv] for lv in LEVELS], axis=0)
        hard = np.mean([per[lv] for lv in (4, 5, 6)], axis=0)
        SUMMARY["curves"][label] = {"steps": steps, "mean_all": allm.round(4).tolist(), "mean_hard": hard.round(4).tolist()}
        for ax, y in zip(axes, (allm, hard)):
            ax.plot(steps, y, color=color, ls=ls, marker="o", ms=5, mec="white", mew=1, label=label)
    for ax, title in zip(axes, ("All six levels", "Hard levels only (L4–L6)")):
        ax.set_title(title, loc="left")
        ax.set_xlabel("Training step")
        ax.set_ylim(0, 0.85 if "All" in title else 0.6)
        pct(ax)
    axes[0].set_ylabel("Mean solve rate (test set)")
    axes[0].axvline(300, color=INK2, lw=0.8, zorder=0)
    axes[0].text(305, 0.02, "300: end of first run,\nthen resumed to 500", color=INK2, fontsize=8, va="bottom")
    steps06, per06 = curve(SIZES["0.6B"][2], SIZES["0.6B"][1])
    y250 = np.mean([per06[lv][steps06.index(250)] for lv in LEVELS])
    axes[0].annotate("0.6B collapses\nat step 250,\nrecovers by 300", (250, y250), (128, 0.02), fontsize=8, color=INK2,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    axes[0].legend(loc="upper left", ncol=2)
    fig.suptitle("Learning curves: most of the gain comes in the first 150 steps", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "03_learning_curves")


def fig_landscape_3d():
    """3D surfaces: training step × level × solve rate, one panel per model size."""
    fig = plt.figure(figsize=(15, 5.2))
    for i, (size, (_, base, run)) in enumerate(SIZES.items()):
        steps, per = curve(run, base)
        X, Y = np.meshgrid(steps, LEVELS)
        Z = np.array([per[lv] for lv in LEVELS])
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.plot_surface(X, Y, Z, cmap=SEQ, vmin=0, vmax=1, edgecolor="white", linewidth=0.3, antialiased=True)
        ax.set_zlim(0, 1)
        ax.set_yticks(LEVELS, [LEVEL_SHORT[lv] for lv in LEVELS])
        ax.set_zticks([0, .5, 1], ["0%", "50%", "100%"])
        ax.set_xlabel("Training step", labelpad=6)
        ax.set_ylabel("Level", labelpad=4)
        ax.view_init(elev=28, azim=-128)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor((1, 1, 1, 0))
            a.pane.set_edgecolor(GRID)
        ax.set_title(f"Qwen3-{size}", loc="left")
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=fig.axes, shrink=0.6, pad=0.02, format=matplotlib.ticker.PercentFormatter(1.0))
    cb.set_label("Solve rate (test set)")
    fig.suptitle("Learning landscape: easy levels fill in first, the hard 6×6 level (L6) stays low",
                 x=0.01, ha="left", fontweight="bold", fontsize=12, y=0.86)
    save(fig, "04_learning_landscape_3d")


def fig_heatmaps():
    """Level × checkpoint heatmaps for every run: shows collapses at a glance."""
    runs = [("Qwen3-0.6B", "grpo_qwen3-0.6b", "baseline_qwen3-0.6b"),
            ("Qwen3-1.7B", "grpo_qwen3-1.7b", "baseline_qwen3-1.7b"),
            ("Qwen3-4B", "grpo_qwen3-4b", "baseline_qwen3-4b"),
            ("Qwen2.5-1.5B", "grpo_qwen2.5-1.5b", "baseline_qwen2.5-1.5b"),
            ("Qwen3-1.7B, curriculum", "grpo_qwen3-1.7b-curriculum", "baseline_qwen3-1.7b"),
            ("Qwen3-1.7B, 4×4 only", "grpo_qwen3-1.7b-4x4only", "baseline_qwen3-1.7b")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.6), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.32, "wspace": 0.08})
    for ax, (title, run, base) in zip(axes.flat, runs):
        steps, per = curve(run, base)
        Z = np.array([per[lv] for lv in LEVELS])
        edges = [s - 25 for s in steps] + [steps[-1] + 25]  # one 50-step-wide cell per checkpoint
        im = ax.pcolormesh(edges, np.arange(0.5, 7.5), Z, cmap=SEQ, vmin=0, vmax=1, edgecolors="white", linewidth=1.5)
        ax.set_xlim(-25, 525)
        ax.set_ylim(6.5, 0.5)
        ax.set_yticks(LEVELS, [LEVEL_SHORT[lv] for lv in LEVELS])
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.grid(False)
        ax.set_title(title, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        if steps[-1] < 500:
            ax.text(412, 3.5, "trained for\n300 steps", ha="center", va="center", color=INK2, fontsize=8.5)
    for ax in axes[1]:
        ax.set_xlabel("Training step (0 = base model)", fontsize=9)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.015, format=matplotlib.ticker.PercentFormatter(1.0))
    cb.set_label("Solve rate (test set)")
    fig.suptitle("Every checkpoint of every run. Pale columns are collapses: 0.6B at step 250, 4×4-only at 300",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    save(fig, "05_heatmaps_all_runs")


def fig_dynamics():
    """Training dynamics from the training logs: reward, solve rate, answer length, gradient norm, dead groups,
    and the share of 4x4 vs 6x6 training puzzles solved."""
    panels = [("reward", "Total reward (weighted)", None),
              ("rewards/solve/mean", "Training puzzles solved", "pct"),
              ("completions/mean_length", "Answer length (tokens)", None),
              ("grad_norm", "Gradient norm (before clipping)", None),
              ("frac_reward_zero_std", "Groups with no learning signal\n(all 8 answers same reward)", "pct"),
              ("solve_L6", "Training puzzles solved, hardest level (L6)", "pct")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.4), sharex=True)
    for size, (_, _, run) in SIZES.items():
        log = train_log(run)
        steps = np.array([r["step"] for r in log])
        for ax, (key, title, fmt) in zip(axes.flat, panels):
            y = np.array([float(r.get(key, np.nan)) for r in log])
            ok = ~np.isnan(y)
            ax.plot(steps[ok], y[ok], color=SIZE_COLOR[size], lw=0.8, alpha=0.25)
            ax.plot(steps, ema(y), color=SIZE_COLOR[size], lw=2.2, label=f"Qwen3-{size}")
    for ax, (key, title, fmt) in zip(axes.flat, panels):
        ax.set_title(title, loc="left")
        if fmt == "pct":
            pct(ax)
        if key == "grad_norm":
            ax.set_yscale("log")
            ax.set_title("Gradient norm (log scale). 0.6B spikes\nto ~50 just before its collapse at step 250", loc="left")
        ax.axvline(300, color=INK2, lw=0.8, zorder=0)
    for ax in axes[1]:
        ax.set_xlabel("Training step")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Training dynamics (thin: per step, thick: smoothed). Small models cut their answers to ~100 tokens",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "06_training_dynamics")


def fig_curriculum_transfer():
    """Fixed mix vs adaptive curriculum vs 4×4-only training (all Qwen3-1.7B, first 300 steps)."""
    runs = [("fixed mix of all levels", "grpo_qwen3-1.7b", BLUE),
            ("adaptive curriculum", "grpo_qwen3-1.7b-curriculum", ORANGE),
            ("4×4 puzzles only", "grpo_qwen3-1.7b-4x4only", AQUA)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    SUMMARY["curriculum_transfer"] = {}
    for label, run, color in runs:
        steps, per = curve(run, "baseline_qwen3-1.7b")
        keep = [i for i, s in enumerate(steps) if s <= 300]
        st = [steps[i] for i in keep]
        small = np.mean([[per[lv][i] for i in keep] for lv in (1, 2, 3, 4)], axis=0)
        big = np.mean([[per[lv][i] for i in keep] for lv in (5, 6)], axis=0)
        SUMMARY["curriculum_transfer"][label] = {"steps": st, "4x4": small.round(4).tolist(), "6x6": big.round(4).tolist()}
        axes[0].plot(st, small, color=color, marker="o", ms=5, mec="white", label=label)
        axes[1].plot(st, big, color=color, marker="o", ms=5, mec="white", label=label)
    log = train_log("grpo_qwen3-1.7b-curriculum")
    axes[2].step([r["step"] for r in log], [float(r.get("curriculum_level", np.nan)) for r in log], where="post",
                 color=ORANGE, lw=2.2)
    axes[2].set_yticks(LEVELS, [LEVEL_SHORT[lv] for lv in LEVELS])
    axes[2].set_ylim(0.5, 6.5)
    axes[2].set_title("Curriculum level during training", loc="left")
    axes[2].text(150, 4.25, "stuck at L4: never reaches 80% solved,\nso never sees a 6×6 puzzle", fontsize=8.5,
                 color=INK2, va="bottom")
    axes[0].set_title("4×4 levels (L1–L4)", loc="left")
    axes[1].set_title("6×6 levels (L5–L6): transfer to an unseen size", loc="left")
    for ax in axes[:2]:
        ax.set_ylim(0, 1)
        pct(ax)
    axes[0].set_ylabel("Mean solve rate (test set)")
    for ax in axes:
        ax.set_xlabel("Training step")
    axes[0].legend(loc="upper left")
    fig.suptitle("Qwen3-1.7B: the curriculum helps only briefly, and 4×4-only training does not transfer to 6×6",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "07_curriculum_and_transfer")


def fig_families():
    """Qwen2.5-1.5B (TinyZero's family) vs Qwen3-1.7B, before and after 300 steps of RL."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for label, base, run, color in (("Qwen3-1.7B", "baseline_qwen3-1.7b", "grpo_qwen3-1.7b", BLUE),
                                    ("Qwen2.5-1.5B", "baseline_qwen2.5-1.5b", "grpo_qwen2.5-1.5b", ORANGE)):
        b, t = evals(base)["base"], evals(run)["checkpoint-300"]
        ax.plot(LEVELS, [b[lv]["solve_rate"] for lv in LEVELS], color=color, ls=(0, (4, 3)), lw=1.6, marker="o",
                mfc="white", mec=color, mew=1.6)
        ax.plot(LEVELS, [t[lv]["solve_rate"] for lv in LEVELS], color=color, lw=2.4, marker="o", ms=8, mec="white")
    ax.set_xticks(LEVELS, [LEVEL_LABEL[lv] for lv in LEVELS])
    ax.set_ylim(-0.02, 1.08)
    pct(ax)
    grid_split(ax, 1.03)
    ax.set_ylabel("Puzzles solved (test set)")
    ax.set_title("Same size, different pre-training: Qwen2.5 learns the easy levels only", loc="left")
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=2.4, label="Qwen3-1.7B"),
                       Line2D([], [], color=ORANGE, lw=2.4, label="Qwen2.5-1.5B"),
                       Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 3)), marker="o", mfc="white", label="before RL"),
                       Line2D([], [], color=INK2, lw=2.4, marker="o", label="after RL (300 steps)")],
              loc="upper right", bbox_to_anchor=(1.0, 0.93))
    save(fig, "08_qwen25_vs_qwen3")


def grids_in(text: str, n: int) -> list[tuple]:
    """Complete n×n grids (digits 1..n, n per line, n consecutive lines) written in a text."""
    lines = [ln.split() for ln in text.splitlines()]
    ok = [len(ln) == n and all(t.isdigit() and 1 <= int(t) <= n for t in ln) for ln in lines]
    out, i = [], 0
    while i <= len(lines) - n:
        if all(ok[i:i + n]):
            out.append(tuple(tuple(int(t) for t in lines[j]) for j in range(i, i + n)))
            i += n
        else:
            i += 1
    return out


def trace_stats(path: Path) -> dict:
    rows = load_jsonl(path)
    test = {r["id"]: r for r in load_jsonl(ROOT / "data/test_set.jsonl")}
    n_rows = len(rows)
    wrote = revised = rev_solved = 0
    for r in rows:
        n = len(test[r["id"]]["puzzle"])
        reasoning = r["completion"].split("</reasoning>")[0]
        g = grids_in(reasoning, n)
        final = parse_answer(r["completion"], n)
        if g:
            wrote += 1
            if final is not None and [list(x) for x in g[0]] != final:
                revised += 1
                rev_solved += r["solve"]
    return {"n": n_rows, "mean_length": float(np.mean([r["length"] for r in rows])),
            "truncated": float(np.mean([r["truncated"] for r in rows])),
            "solve": float(np.mean([r["solve"] for r in rows])),
            "writes_grid_in_reasoning": wrote / n_rows, "revises_grid": revised / n_rows,
            "solve_when_revised": rev_solved / revised if revised else None}


def fig_traces():
    """What the reasoning looks like: length, truncation, self-correction; before vs after RL."""
    stats = {}
    for size, (_, base, run) in SIZES.items():
        stats[size] = {"base": trace_stats(RES / base / "eval_completions_base.jsonl"),
                       "rl": trace_stats(RES / run / "eval_completions_checkpoint-500.jsonl")}
    SUMMARY["traces"] = stats
    panels = [("mean_length", "Answer length (tokens)", None),
              ("truncated", "Answers cut off at the 1024-token limit", "pct"),
              ("revises_grid", "Self-correction: writes a full grid in its\nreasoning, then answers with a different one", "pct")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    ys = np.arange(len(SIZES))[::-1]
    for ax, (key, title, fmt) in zip(axes, panels):
        for y, size in zip(ys, SIZES):
            b, t = stats[size]["base"][key], stats[size]["rl"][key]
            ax.plot([b, t], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
            ax.scatter([b], [y], s=70, color="white", edgecolor=BASE_GRAY, linewidth=2, zorder=2)
            ax.scatter([t], [y], s=80, color=SIZE_COLOR[size], edgecolor="white", linewidth=1, zorder=3)
        ax.set_yticks(ys, [f"Qwen3-{s}" for s in SIZES])
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
        if fmt:
            pct(ax, "x")
        ax.set_ylim(-0.6, len(SIZES) - 0.4)
    axes[1].legend(handles=[Line2D([], [], ls="", marker="o", mfc="white", mec=BASE_GRAY, mew=2, ms=8, label="before RL"),
                            Line2D([], [], ls="", marker="o", color=INK2, ms=8, label="after RL (500 steps)")],
                   loc="lower right")
    fig.suptitle("Reasoning traces: the small models stop reasoning; only the 4B model writes, checks and fixes a grid",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "09_reasoning_traces")


def fig_token_budget():
    """Qwen3-4B with a 1024 vs 2048 token answer limit, before and after RL."""
    long_t = evals("grpo_qwen3-4b_2048tok").get("checkpoint-500")
    long_b = evals("baseline_qwen3-4b_2048tok").get("base")
    if not long_t or not long_b:
        print("skip 10_token_budget_4b: 2048-token evaluation not finished")
        return
    short_t, short_b = evals("grpo_qwen3-4b")["checkpoint-500"], evals("baseline_qwen3-4b")["base"]
    SUMMARY["token_budget_4b"] = {k: {lv: d[lv]["solve_rate"] for lv in LEVELS} for k, d in
                                  (("base_1024", short_b), ("base_2048", long_b), ("rl_1024", short_t), ("rl_2048", long_t))}
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    w = 0.2
    bars = [("before RL, 1024 tokens", short_b, "#cce3fd"), ("before RL, 2048 tokens", long_b, "#84b9f3"),
            ("after RL, 1024 tokens", short_t, "#2370cd"), ("after RL, 2048 tokens", long_t, "#0e3d7e")]
    for i, (label, d, color) in enumerate(bars):
        x = np.array(LEVELS) + (i - 1.5) * (w + 0.02)
        ax.bar(x, [d[lv]["solve_rate"] for lv in LEVELS], width=w, color=color, label=label, edgecolor="white", linewidth=1)
    ax.set_xticks(LEVELS, [LEVEL_LABEL[lv] for lv in LEVELS])
    ax.set_ylim(0, 1.08)
    pct(ax)
    grid_split(ax, 1.03)
    ax.set_ylabel("Puzzles solved (test set)")
    ax.set_title("Qwen3-4B: how much the 1024-token answer limit costs", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False)
    save(fig, "10_token_budget_4b")


def fig_probes():
    p = RES / "probes" / "probes.csv"
    rows = read_csv(p)
    if not rows:
        print("skip 11/12 probes: results/probes/probes.csv not there yet")
        return
    name = {"Qwen/Qwen3-0.6B-Base": "0.6B", "Qwen/Qwen3-1.7B-Base": "1.7B", "Qwen/Qwen3-4B-Base": "4B"}
    sizes = [s for s in SIZES if any(name.get(r["model"]) == s for r in rows)]
    combos = [("solution", 4, "Solution digit, 4×4"), ("solution", 6, "Solution digit, 6×6"),
              ("candidates", 4, "Legal digits (exact set), 4×4"), ("candidates", 6, "Legal digits (exact set), 6×6")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True)
    SUMMARY["probes"] = {}
    for ax, (target, grid, title) in zip(axes.flat, combos):
        chance = None
        for size in sizes:
            for variant, ls, lw in (("base", (0, (4, 3)), 1.6), ("trained", "-", 2.4)):
                rr = sorted([r for r in rows if name.get(r["model"]) == size and r["variant"] == variant
                             and r["target"] == target and int(r["grid"]) == grid], key=lambda r: float(r["depth"]))
                if not rr:
                    continue
                d = [float(r["depth"]) for r in rr]
                a = [float(r["accuracy"]) for r in rr]
                chance = float(rr[0]["chance"])
                ax.plot(d, a, color=SIZE_COLOR[size], ls=ls, lw=lw)
                SUMMARY["probes"].setdefault(f"{target}_{grid}x{grid}", {})[f"{size}_{variant}"] = {
                    "best": max(a), "best_depth": d[int(np.argmax(a))], "last": a[-1]}
        if chance is not None:
            ax.axhline(chance, color=INK2, lw=0.8, zorder=0)
            ax.text(0.99, chance, "chance" if target == "solution" else "always guess most common set",
                    color=INK2, fontsize=8, va="center", ha="right", transform=ax.get_yaxis_transform(),
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.set_title(title, loc="left")
        pct(ax)
    for ax in axes[1]:
        ax.set_xlabel("Layer (relative depth: 0 = embeddings, 1 = last layer)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Probe accuracy (held-out puzzles)")
    handles = [Line2D([], [], color=SIZE_COLOR[s], lw=2.4, label=f"Qwen3-{s}") for s in sizes]
    handles += [Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 3)), label="before RL"),
                Line2D([], [], color=INK2, lw=2.4, label="after RL")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Linear probes on the last prompt token: how much of the grid's solution is readable, layer by layer",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "11_probes")


def main():
    for f in (fig_main, fig_gain_3d, fig_learning_curves, fig_landscape_3d, fig_heatmaps, fig_dynamics,
              fig_curriculum_transfer, fig_families, fig_traces, fig_token_budget, fig_probes):
        f()
    (RES / "summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
    print("wrote results/summary.json")


if __name__ == "__main__":
    main()
