"""Reward functions. Each component returns an unweighted value; weights live in the config
and are passed to GRPOConfig(reward_weights=...), so TRL logs every component separately."""
from src.prompts import has_format, parse_answer
from src.sudoku import Grid, rule_fraction

COMPONENTS = ("format", "cell_accuracy", "rules", "solve")


def score(completion: str, puzzle: Grid, solution: Grid) -> dict[str, float]:
    """Unweighted reward components for one completion.

    format: 1 if tags present and grid shape right. cell_accuracy: fraction of blanks correct.
    rules: fraction of valid rows/cols/boxes. solve: 1 if grid == solution.
    cell_accuracy and rules are 0 if any given digit was changed (anti-hacking).
    """
    n = len(puzzle)
    g = parse_answer(completion, n)
    out = {"format": float(has_format(completion, n)), "cell_accuracy": 0.0, "rules": 0.0, "solve": 0.0}
    if g is None:
        return out
    cells = [(r, c) for r in range(n) for c in range(n)]
    blanks = [(r, c) for r, c in cells if puzzle[r][c] == 0]
    givens_kept = all(g[r][c] == puzzle[r][c] for r, c in cells if puzzle[r][c] != 0)
    out["solve"] = float(g == solution)
    if not givens_kept:
        return out
    out["cell_accuracy"] = sum(g[r][c] == solution[r][c] for r, c in blanks) / len(blanks) if blanks else 0.0
    out["rules"] = rule_fraction(g)
    return out


def total(parts: dict[str, float], weights: dict[str, float]) -> float:
    return sum(weights[k] * parts[k] for k in COMPONENTS)


def _component(name: str):
    def fn(completions: list[str], puzzle: list[Grid], solution: list[Grid], **_) -> list[float]:
        return [score(c, p, s)[name] for c, p, s in zip(completions, puzzle, solution)]

    fn.__name__ = name
    return fn


REWARD_FUNCS = [_component(k) for k in COMPONENTS]
