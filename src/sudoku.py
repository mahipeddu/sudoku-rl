"""Sudoku generator, solution counter, checker and serialisation for 4x4 and 6x6 grids."""
import argparse
import hashlib
import json
import random
from pathlib import Path

Grid = list[list[int]]
BOXES = {4: (2, 2), 6: (2, 3)}  # size -> (box rows, box cols)
LEVELS = {  # level -> (size, min blanks, max blanks)
    1: (4, 1, 1),
    2: (4, 2, 2),
    3: (4, 4, 4),
    4: (4, 6, 8),
    5: (6, 6, 6),
    6: (6, 12, 18),
}


def units(n: int) -> list[list[tuple[int, int]]]:
    """All rows, columns and boxes of an n x n grid as lists of (r, c)."""
    br, bc = BOXES[n]
    rows = [[(r, c) for c in range(n)] for r in range(n)]
    cols = [[(r, c) for r in range(n)] for c in range(n)]
    boxes = [[(r0 + i, c0 + j) for i in range(br) for j in range(bc)]
             for r0 in range(0, n, br) for c0 in range(0, n, bc)]
    return rows + cols + boxes


def candidates(g: Grid, r: int, c: int) -> list[int]:
    """Digits that can legally go in cell (r, c)."""
    n = len(g)
    br, bc = BOXES[n]
    r0, c0 = r - r % br, c - c % bc
    used = set(g[r]) | {g[i][c] for i in range(n)}
    used |= {g[r0 + i][c0 + j] for i in range(br) for j in range(bc)}
    return [d for d in range(1, n + 1) if d not in used]


def _first_blank(g: Grid) -> tuple[int, int] | None:
    return next(((r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v == 0), None)


def count_solutions(g: Grid, limit: int = 2) -> int:
    """Number of solutions of g, stopping early at `limit`. Does not modify g."""
    g = [row[:] for row in g]
    found = 0

    def rec() -> None:
        nonlocal found
        pos = _first_blank(g)
        if pos is None:
            found += 1
            return
        r, c = pos
        for d in candidates(g, r, c):
            g[r][c] = d
            rec()
            g[r][c] = 0
            if found >= limit:
                return

    rec()
    return found


def random_full_grid(n: int, rng: random.Random) -> Grid:
    """Random complete valid grid via randomized backtracking."""
    g = [[0] * n for _ in range(n)]

    def rec() -> bool:
        pos = _first_blank(g)
        if pos is None:
            return True
        r, c = pos
        digits = candidates(g, r, c)
        rng.shuffle(digits)
        for d in digits:
            g[r][c] = d
            if rec():
                return True
        g[r][c] = 0
        return False

    rec()
    return g


def make_puzzle(level: int, rng: random.Random) -> tuple[Grid, Grid]:
    """(puzzle, solution) for a level, with a unique solution. 0 marks blanks."""
    n, lo, hi = LEVELS[level]
    target = rng.randint(lo, hi)
    while True:
        sol = random_full_grid(n, rng)
        puz = [row[:] for row in sol]
        cells = [(r, c) for r in range(n) for c in range(n)]
        rng.shuffle(cells)
        blanks = 0
        for r, c in cells:
            if blanks == target:
                break
            puz[r][c] = 0
            if count_solutions(puz) == 1:
                blanks += 1
            else:
                puz[r][c] = sol[r][c]
        if blanks == target:
            return puz, sol


def rule_fraction(g: Grid) -> float:
    """Fraction of rows/cols/boxes holding exactly the digits 1..n (0s and out-of-range digits fail)."""
    n = len(g)
    us = units(n)
    full = set(range(1, n + 1))
    return sum({g[r][c] for r, c in u} == full for u in us) / len(us)


def is_solved(g: Grid, puzzle: Grid) -> bool:
    """True if g is a complete valid grid that keeps every given of puzzle."""
    givens = all(p == 0 or p == v for prow, grow in zip(puzzle, g) for p, v in zip(prow, grow))
    return givens and rule_fraction(g) == 1.0


def to_text(g: Grid) -> str:
    """Rows of space-separated digits, one row per line."""
    return "\n".join(" ".join(map(str, row)) for row in g)


def puzzle_hash(g: Grid) -> str:
    return hashlib.sha1(to_text(g).encode()).hexdigest()


def record(level: int, puz: Grid, sol: Grid) -> dict:
    return {"level": level, "size": len(puz), "puzzle": puz, "solution": sol, "hash": puzzle_hash(puz)}


def make_test_set(seed: int, per_level: int = 200) -> list[dict]:
    """Fixed held-out set: `per_level` distinct puzzles for every level."""
    rng = random.Random(seed)
    out = []
    for level in LEVELS:
        seen: set[str] = set()
        while len(seen) < per_level:
            rec = record(level, *make_puzzle(level, rng))
            if rec["hash"] not in seen:
                seen.add(rec["hash"])
                out.append(rec | {"id": f"L{level}-{len(seen) - 1:03d}"})
    return out


def sample_train(level: int, rng: random.Random, exclude: set[str]) -> dict:
    """Random training puzzle whose hash is not in `exclude` (the test set)."""
    while True:
        rec = record(level, *make_puzzle(level, rng))
        if rec["hash"] not in exclude:
            return rec


def save_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate the fixed held-out test set.")
    ap.add_argument("--out", default="data/test_set.jsonl")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--per_level", type=int, default=200)
    a = ap.parse_args()
    rows = make_test_set(a.seed, a.per_level)
    save_jsonl(rows, a.out)
    print(f"wrote {len(rows)} puzzles to {a.out}")
