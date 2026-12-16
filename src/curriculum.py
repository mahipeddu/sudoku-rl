"""Training puzzles for GRPO: a fixed mix of levels, or an adaptive curriculum.

GRPOTrainer needs a map-style `datasets.Dataset`. We give it one row per index (`idx`) and build the
puzzle lazily with `with_transform`, so the level can depend on training progress. Every index is built
once and cached: GRPO's sampler fetches the same index `num_generations` times (and again on every
gradient-accumulation step), and all those copies must be the same puzzle, or the group advantages are
meaningless.
"""
import random
from collections import deque

from datasets import Dataset

from src.prompts import build_prompt
from src.sudoku import LEVELS, sample_train

COLUMNS = ("prompt", "puzzle", "solution", "level")


class Curriculum:
    """Chooses the level of each new training puzzle.

    fixed:    uniform over `levels`.
    adaptive: start at levels[0]. Once the solve rate over the last `window` completions at the current
              level reaches `threshold`, move to the next level in `levels` (never back). With
              probability `review`, a puzzle is drawn uniformly from the levels already passed instead.
    """

    def __init__(self, levels: list[int], mode: str = "fixed", threshold: float = 0.8, window: int = 256,
                 review: float = 0.2, seed: int = 0):
        if mode not in ("fixed", "adaptive"):
            raise ValueError(f"curriculum must be 'fixed' or 'adaptive', got {mode!r}")
        if not levels or any(lv not in LEVELS for lv in levels):
            raise ValueError(f"levels must be a non-empty subset of {sorted(LEVELS)}, got {levels}")
        if mode == "adaptive" and list(levels) != sorted(set(levels)):
            raise ValueError(f"adaptive curriculum needs increasing, distinct levels, got {levels}")
        self.levels, self.mode = list(levels), mode
        self.threshold, self.window, self.review = threshold, window, review
        self.rng = random.Random(seed)
        self.stage = 0
        self.recent: deque[float] = deque(maxlen=window)
        self.promotions: list[dict] = []  # {"step", "level"} for every level change

    @property
    def level(self) -> int:
        """Current level of the adaptive curriculum (first level in fixed mode)."""
        return self.levels[self.stage]

    def sample_level(self) -> int:
        if self.mode == "fixed":
            return self.rng.choice(self.levels)
        if self.stage > 0 and self.rng.random() < self.review:
            return self.rng.choice(self.levels[:self.stage])
        return self.level

    def update(self, levels: list[int], solved: list[float], step: int | None = None) -> bool:
        """Record solve outcomes (one per completion). Returns True if the curriculum moved up a level.

        Only completions at the current level count; review puzzles and puzzles generated before the
        last promotion are ignored.
        """
        if self.mode != "adaptive":
            return False
        self.recent.extend(s for lv, s in zip(levels, solved) if lv == self.level)
        full = len(self.recent) == self.window
        if full and sum(self.recent) / self.window >= self.threshold and self.stage < len(self.levels) - 1:
            self.stage += 1
            self.recent.clear()
            self.promotions.append({"step": step, "level": self.level})
            return True
        return False

    def state_dict(self) -> dict:
        return {"stage": self.stage, "recent": list(self.recent), "promotions": self.promotions,
                "rng": self.rng.getstate()}

    def load_state_dict(self, s: dict) -> None:
        self.stage, self.promotions = s["stage"], s["promotions"]
        self.recent = deque(s["recent"], maxlen=self.window)
        st = s["rng"]  # JSON turns the state tuple into lists
        self.rng.setstate((st[0], tuple(st[1]), st[2]))


class PuzzleStream:
    """Lazily generated, cached training puzzles at the levels the curriculum asks for."""

    def __init__(self, curriculum: Curriculum, seed: int, exclude: set[str]):
        self.curriculum = curriculum
        self.rng = random.Random(seed)
        self.exclude = exclude  # test-set hashes, never trained on
        self.cache: dict[int, dict] = {}

    def get(self, idx: int) -> dict:
        if idx not in self.cache:
            level = self.curriculum.sample_level()
            rec = sample_train(level, self.rng, self.exclude)
            self.cache[idx] = {"prompt": build_prompt(rec["puzzle"]), "puzzle": rec["puzzle"],
                               "solution": rec["solution"], "level": level}
        return self.cache[idx]

    def transform(self, batch: dict) -> dict:
        rows = [self.get(int(i)) for i in batch["idx"]]
        return {k: [r[k] for r in rows] for k in COLUMNS}

    def dataset(self, size: int) -> Dataset:
        return Dataset.from_dict({"idx": list(range(size))}).with_transform(self.transform)
