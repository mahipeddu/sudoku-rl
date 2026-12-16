from src.rewards import REWARD_FUNCS, score, total
from src.sudoku import rule_fraction

SOL = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
PUZ = [[0, 0, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
W = {"format": 0.2, "cell_accuracy": 1.0, "rules": 0.5, "solve": 2.0}


def answer(g):
    return "ok </reasoning>\n<answer>\n" + "\n".join(" ".join(map(str, r)) for r in g) + "\n</answer>"


def test_correct():
    s = score(answer(SOL), PUZ, SOL)
    assert s == {"format": 1.0, "cell_accuracy": 1.0, "rules": 1.0, "solve": 1.0}
    assert abs(total(s, W) - 3.7) < 1e-9


def test_half_correct():
    g = [r[:] for r in SOL]
    g[0][1] = 1  # one of two blanks wrong
    s = score(answer(g), PUZ, SOL)
    assert s["cell_accuracy"] == 0.5 and s["solve"] == 0.0 and s["rules"] < 1.0 and s["format"] == 1.0


def test_changed_given_zeroes_cell_accuracy_and_rules():
    g = [r[:] for r in SOL]
    g[3][3] = 3  # change a given, blanks still correct
    s = score(answer(g), PUZ, SOL)
    assert s["cell_accuracy"] == 0.0 and s["rules"] == 0.0 and s["solve"] == 0.0


def test_valid_grid_ignoring_givens_gets_no_rules():
    other = [[2, 1, 4, 3], [4, 3, 2, 1], [1, 2, 3, 4], [3, 4, 1, 2]]  # a different valid sudoku
    assert rule_fraction(other) == 1.0
    s = score(answer(other), PUZ, SOL)
    assert s["rules"] == 0.0 and s["cell_accuracy"] == 0.0 and s["format"] == 1.0


def test_copying_input_earns_nothing():
    s = score(answer(PUZ), PUZ, SOL)  # zeros left in place
    assert s == {"format": 0.0, "cell_accuracy": 0.0, "rules": 0.0, "solve": 0.0}
    assert rule_fraction(PUZ) < 1.0
    assert rule_fraction([[0] * 4 for _ in range(4)]) == 0.0


def test_out_of_range_digits_fail_rules():
    g = [r[:] for r in SOL]
    g[0][0] = 5  # out of range for 4x4
    assert rule_fraction(g) == 9 / 12  # row 0, col 0, box 0 fail
    assert score(answer(g), PUZ, SOL)["rules"] == 0.0  # parser rejects the grid


def test_garbage():
    assert score("blah", PUZ, SOL) == {"format": 0.0, "cell_accuracy": 0.0, "rules": 0.0, "solve": 0.0}


def test_trl_wrappers():
    comps = [answer(SOL), "junk"]
    out = {f.__name__: f(completions=comps, puzzle=[PUZ, PUZ], solution=[SOL, SOL], prompts=["", ""]) for f in REWARD_FUNCS}
    assert out["solve"] == [1.0, 0.0] and out["format"] == [1.0, 0.0]
