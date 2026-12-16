import random

import pytest

from src.sudoku import (LEVELS, count_solutions, is_solved, make_puzzle, make_test_set, puzzle_hash,
                        random_full_grid, rule_fraction, sample_train, to_text)

SOL4 = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]


@pytest.mark.parametrize("n", [4, 6])
def test_full_grid_valid(n):
    for s in range(20):
        g = random_full_grid(n, random.Random(s))
        assert rule_fraction(g) == 1.0


def test_count_solutions():
    assert count_solutions(SOL4) == 1
    empty = [[0] * 4 for _ in range(4)]
    assert count_solutions(empty, limit=10) == 10
    assert count_solutions(empty, limit=1000) == 288  # known number of 4x4 sudokus
    ambiguous = [row[:] for row in SOL4]
    for r, c in [(0, 0), (0, 2), (1, 0), (1, 2)]:  # 1 3 / 3 1 rectangle: swappable
        ambiguous[r][c] = 0
    assert count_solutions(ambiguous) == 2


@pytest.mark.parametrize("level", list(LEVELS))
def test_make_puzzle(level):
    n, lo, hi = LEVELS[level]
    rng = random.Random(level)
    for _ in range(10):
        puz, sol = make_puzzle(level, rng)
        blanks = sum(v == 0 for row in puz for v in row)
        assert len(puz) == n and lo <= blanks <= hi
        assert count_solutions(puz) == 1
        assert is_solved(sol, puz)
        assert all(p in (0, s) for pr, sr in zip(puz, sol) for p, s in zip(pr, sr))


def test_checker():
    puz = [row[:] for row in SOL4]
    puz[0][0] = 0
    assert is_solved(SOL4, puz)
    bad = [row[:] for row in SOL4]
    bad[0][0], bad[0][1] = 2, 1  # swap breaks columns
    assert not is_solved(bad, puz)
    assert rule_fraction(bad) < 1.0


def test_serialisation_and_hash():
    assert to_text(SOL4).splitlines()[0] == "1 2 3 4"
    assert puzzle_hash(SOL4) == puzzle_hash([r[:] for r in SOL4])


def test_test_set_deterministic_and_disjoint():
    a, b = make_test_set(7, per_level=5), make_test_set(7, per_level=5)
    assert a == b and len(a) == 5 * len(LEVELS)
    exclude = {r["hash"] for r in a}
    rng = random.Random(0)
    for _ in range(200):  # L1 has few distinct puzzles, so collisions would happen without the check
        assert sample_train(1, rng, exclude)["hash"] not in exclude
