"""Linear probes: does the hidden state at the end of the prompt encode the grid, layer by layer?

For every blank cell, from the hidden state of the last prompt token (where the model has read the
whole puzzle and is about to answer), a linear probe predicts
  solution   which digit goes in the cell (the model would have to have solved it)        chance 1/n
  candidates which digits are legal there given the current grid (n binary labels)        exact-set accuracy
One ridge probe per cell, fitted in closed form (dual form, as there are fewer puzzles than dimensions),
the ridge strength picked on a validation split, scores on held-out puzzles.

    python -m src.probe                       # all models in MODELS, base and trained
    python -m src.probe --n 300 --models Qwen/Qwen3-0.6B-Base   # quick check
Writes results/probes/probes.csv.
"""
import argparse
import csv
import os
import random
from pathlib import Path

import torch

from src.prompts import build_prompt
from src.sudoku import candidates, make_puzzle

MODELS = [  # (base model, trained adapter)
    ("Qwen/Qwen3-0.6B-Base", "results/grpo_qwen3-0.6b/checkpoint-500"),
    ("Qwen/Qwen3-1.7B-Base", "results/grpo_qwen3-1.7b/checkpoint-500"),
    ("Qwen/Qwen3-4B-Base", "results/grpo_qwen3-4b/checkpoint-500"),
]
GRIDS = {4: 4, 6: 6}  # grid size -> the hardest level of that size (most blanks)
LAMBDAS = [1e-2, 1e-1, 1, 10, 100, 1000]
FIELDS = ["model", "variant", "grid", "layer", "n_layers", "depth", "target", "accuracy", "chance"]


def make_set(size: int, n: int, seed: int) -> list[tuple[list, list]]:
    rng = random.Random(seed)
    level = GRIDS[size]
    return [make_puzzle(level, rng) for _ in range(n)]


@torch.no_grad()
def last_token_states(model, tok, prompts: list[str], batch: int = 32) -> torch.Tensor:
    """(layers+1, N, d) hidden states at each prompt's last token (fp16, CPU)."""
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        hs = model(**enc, output_hidden_states=True, logits_to_keep=1).hidden_states  # skip full-vocab logits
        last = enc["attention_mask"].sum(1) - 1  # right padding
        rows = torch.arange(len(last), device=last.device)
        out.append(torch.stack([h[rows, last] for h in hs]).half().cpu())
    return torch.cat(out, dim=1)


def targets(puzzles: list[tuple[list, list]], size: int):
    """Per cell: blank mask (N, C), solution one-hot (N, C, n), candidate bits (N, C, n)."""
    N, C = len(puzzles), size * size
    blank = torch.zeros(N, C, dtype=torch.bool)
    sol = torch.zeros(N, C, size)
    cand = torch.zeros(N, C, size)
    for i, (p, s) in enumerate(puzzles):
        for r in range(size):
            for c in range(size):
                if p[r][c] == 0:
                    k = r * size + c
                    blank[i, k] = True
                    sol[i, k, s[r][c] - 1] = 1
                    for d in candidates(p, r, c):
                        cand[i, k, d - 1] = 1
    return blank, sol, cand


def fit_eval(X: torch.Tensor, blank, sol, cand, split) -> dict[str, float]:
    """Ridge probes for every cell on one layer's features X (N, d); accuracy on the test split."""
    tr, va, te = split
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-4
    X = (X - mu) / sd
    hits = {"solution": [0, 0], "candidates": [0, 0]}
    for k in range(blank.shape[1]):
        idx = {name: s[blank[s, k]] for name, s in zip(("tr", "va", "te"), (tr, va, te))}
        if len(idx["tr"]) < 10 or len(idx["te"]) == 0:
            continue
        Xtr = X[idx["tr"]]
        Y = torch.cat([sol[idx["tr"], k], cand[idx["tr"], k]], 1).to(X)
        Y_mean = Y.mean(0)
        K = Xtr @ Xtr.T
        evals, evecs = torch.linalg.eigh(K)
        proj = evecs.T @ (Y - Y_mean)

        def predict(lam, rows):
            alpha = evecs @ (proj / (evals + lam * len(idx["tr"]))[:, None])
            return X[rows] @ (Xtr.T @ alpha) + Y_mean

        n = sol.shape[2]

        def scores(P, rows):
            s_ok = (P[:, :n].argmax(1) == sol[rows, k].argmax(1).to(X.device)).float()
            c_ok = ((P[:, n:] > 0.5) == cand[rows, k].bool().to(X.device)).all(1).float()
            return s_ok, c_ok

        best = max(LAMBDAS, key=lambda lam: sum(x.sum().item() for x in scores(predict(lam, idx["va"]), idx["va"]))
                   if len(idx["va"]) else 0)
        s_ok, c_ok = scores(predict(best, idx["te"]), idx["te"])
        hits["solution"][0] += s_ok.sum().item(); hits["solution"][1] += len(s_ok)
        hits["candidates"][0] += c_ok.sum().item(); hits["candidates"][1] += len(c_ok)
    return {t: h[0] / max(h[1], 1) for t, h in hits.items()}


def majority_candidates(blank, cand, split) -> float:
    """Exact-set accuracy of always predicting each cell's most common candidate set (from train)."""
    tr, _, te = split
    ok = tot = 0
    for k in range(blank.shape[1]):
        trk, tek = tr[blank[tr, k]], te[blank[te, k]]
        if len(trk) == 0 or len(tek) == 0:
            continue
        sets, counts = torch.unique(cand[trk, k], dim=0, return_counts=True)
        mode = sets[counts.argmax()]
        ok += (cand[tek, k] == mode).all(1).sum().item()
        tot += len(tek)
    return ok / max(tot, 1)


def load(model_name: str, lora: str | None, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    if lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora)
    return model.to(device).eval(), tok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3000, help="puzzles per grid size (60/20/20 split)")
    ap.add_argument("--models", nargs="*", default=None, help="subset of base model names")
    ap.add_argument("--out", default="results/probes/probes.csv")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = {size: make_set(size, a.n, seed=100 + size) for size in GRIDS}
    tg = {size: targets(sets[size], size) for size in GRIDS}
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(a.n, generator=g)
    split = (perm[:int(.6 * a.n)], perm[int(.6 * a.n):int(.8 * a.n)], perm[int(.8 * a.n):])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # keep (model, variant) pairs already in the CSV, so an interrupted run only redoes what is missing
    rows = list(csv.DictReader(out.open())) if out.exists() else []
    done = {(r["model"], r["variant"]) for r in rows}
    for model_name, lora in MODELS:
        if a.models and model_name not in a.models:
            continue
        for variant, adapter in (("base", None), ("trained", lora)):
            if (model_name, variant) in done:
                continue
            model, tok = load(model_name, adapter, device)
            for size in GRIDS:
                H = last_token_states(model, tok, [build_prompt(p) for p, _ in sets[size]])
                L = H.shape[0] - 1
                blank, sol, cand = tg[size]
                chance = {"solution": 1 / size, "candidates": majority_candidates(blank, cand, split)}
                for layer in range(L + 1):
                    res = fit_eval(H[layer].to(device, torch.float32), blank, sol, cand, split)
                    for t, acc in res.items():
                        rows.append({"model": model_name, "variant": variant, "grid": size, "layer": layer,
                                     "n_layers": L, "depth": round(layer / L, 4), "target": t,
                                     "accuracy": round(acc, 4), "chance": round(chance[t], 4)})
                print(model_name, variant, f"{size}x{size}", "best solution",
                      max((r["accuracy"] for r in rows if r["model"] == model_name and r["variant"] == variant
                          and int(r["grid"]) == size and r["target"] == "solution"), key=float), flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
            with out.open("w", newline="") as f:  # rewrite after every model, so partial results survive
                w = csv.DictWriter(f, FIELDS)
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
