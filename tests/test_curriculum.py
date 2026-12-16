import json
from pathlib import Path

import pytest

from src.curriculum import Curriculum, PuzzleStream
from src.sudoku import is_solved, load_jsonl
from src.train import check_config, load_config, make_solve_reward, prompts_per_step

CONFIGS = sorted(Path("configs").glob("*.yaml"))


def test_fixed_samples_only_given_levels():
    c = Curriculum([1, 3], "fixed", seed=0)
    assert {c.sample_level() for _ in range(200)} == {1, 3}
    assert not c.update([1] * 10, [1.0] * 10)


def test_adaptive_promotes_and_reviews():
    c = Curriculum([1, 2, 3], "adaptive", threshold=0.5, window=4, review=0.3, seed=0)
    assert {c.sample_level() for _ in range(50)} == {1}
    assert not c.update([1, 1, 1], [1.0, 1.0, 1.0], step=1)  # window not full yet
    assert not c.update([2, 2], [1.0, 1.0], step=1)  # other levels do not count
    assert c.update([1], [0.0], step=2)  # 3/4 >= 0.5
    assert c.level == 2 and c.promotions == [{"step": 2, "level": 2}] and len(c.recent) == 0
    assert {c.sample_level() for _ in range(200)} == {1, 2}
    assert not c.update([2] * 4, [0.0, 0.0, 0.0, 1.0])  # 1/4 < 0.5
    c.update([2] * 4, [1.0] * 4)
    c.update([3] * 4, [1.0] * 4)
    assert c.level == 3 and not c.update([3] * 4, [1.0] * 4)  # stays at the last level


def test_adaptive_rejects_unsorted_levels():
    with pytest.raises(ValueError):
        Curriculum([2, 1], "adaptive")
    with pytest.raises(ValueError):
        Curriculum([7], "fixed")


def test_state_roundtrip_through_json():
    c = Curriculum([1, 2], "adaptive", threshold=0.5, window=2, seed=3)
    c.update([1, 1], [1.0, 1.0], step=5)
    c.recent.append(1.0)
    d = Curriculum([1, 2], "adaptive", threshold=0.5, window=2, seed=99)
    d.load_state_dict(json.loads(json.dumps(c.state_dict())))
    assert d.level == 2 and list(d.recent) == [1.0] and d.promotions == c.promotions
    assert [c.sample_level() for _ in range(20)] == [d.sample_level() for _ in range(20)]


def test_stream_caches_and_excludes():
    test_hashes = {r["hash"] for r in load_jsonl("data/test_set.jsonl")}
    s = PuzzleStream(Curriculum([1, 4, 6], "fixed", seed=0), seed=1, exclude=test_hashes)
    ds = s.dataset(40)
    first = ds[7]
    assert ds[7] == first  # same index -> same puzzle, every time
    rows = ds.__getitems__([7, 7, 7, 8])  # what the DataLoader calls for a GRPO group
    assert rows[0] == rows[1] == rows[2] == first
    for i in range(40):
        r = ds[i]
        assert set(r) == {"prompt", "puzzle", "solution", "level"}
        assert r["level"] in (1, 4, 6) and len(r["puzzle"]) == (6 if r["level"] == 6 else 4)
        assert is_solved(r["solution"], r["puzzle"])
        assert r["prompt"].endswith("<reasoning>")
    from src.sudoku import puzzle_hash
    assert not {puzzle_hash(r["puzzle"]) for r in s.cache.values()} & test_hashes


def test_solve_reward_updates_curriculum_and_logs(tmp_path):
    c = Curriculum([1, 2], "adaptive", threshold=0.5, window=2, seed=0)
    f = make_solve_reward(c, tmp_path / "dump.jsonl", dump_every=5)
    sol = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
    puz = [[0, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
    good = "x </reasoning>\n<answer>\n" + "\n".join(" ".join(map(str, r)) for r in sol) + "\n</answer>"
    logged = {}

    class State:
        global_step = 10

    out = f(completions=[good, "junk"], puzzle=[puz, puz], solution=[sol, sol], level=[1, 1],
            prompts=["", ""], trainer_state=State(), log_metric=lambda k, v: logged.__setitem__(k, v))
    assert out == [1.0, 0.0] and f.__name__ == "solve"
    assert logged == {"solve_L1": 0.5, "curriculum_level": 2} and c.level == 2
    rows = load_jsonl(tmp_path / "dump.jsonl")
    assert len(rows) == 2 and rows[0]["step"] == 10 and rows[0]["solve"] == 1.0


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_configs_valid(path):
    cfg = load_config(path)
    if path.name == "default.yaml":
        return  # run / model left empty on purpose
    check_config(cfg)
    assert prompts_per_step(cfg) * cfg["grpo"]["num_generations"] == 64
    Curriculum(cfg["data"]["levels"], cfg["data"]["curriculum"])


def test_run_names_unique():
    runs = [load_config(p)["run"] for p in CONFIGS if p.name != "default.yaml"]
    assert len(runs) == len(set(runs))
