"""Recovery after crashes / power cuts: half-written checkpoints, logs and result files."""
import csv
import json

from src.evaluate import FIELDS, write_csv
from src.train import CKPT_FILES, is_complete, last_checkpoint, trim_jsonl


def make_ckpt(root, step, files=CKPT_FILES, empty=()):
    d = root / f"checkpoint-{step}"
    d.mkdir(parents=True)
    for f in files:
        (d / f).write_text("" if f in empty else "x")
    return d


def test_last_checkpoint_skips_half_written(tmp_path):
    make_ckpt(tmp_path, 50)
    make_ckpt(tmp_path, 100)
    make_ckpt(tmp_path, 150, files=CKPT_FILES[:-1])  # power cut before curriculum.json
    make_ckpt(tmp_path, 200, empty=("optimizer.pt",))  # file created but never flushed
    (tmp_path / "checkpoint-250.incomplete").mkdir()
    assert last_checkpoint(tmp_path).name == "checkpoint-100"
    assert not is_complete(tmp_path / "checkpoint-150") and is_complete(tmp_path / "checkpoint-50")
    assert last_checkpoint(tmp_path / "nothing") is None


def test_last_checkpoint_sorts_numerically(tmp_path):
    for s in (50, 100, 1000, 300):
        make_ckpt(tmp_path, s)
    assert last_checkpoint(tmp_path).name == "checkpoint-1000"


def test_trim_jsonl_drops_redone_steps_and_broken_line(tmp_path):
    p = tmp_path / "train_log.jsonl"
    rows = [{"step": s, "reward": 1.0} for s in (1, 2, 3, 4, 5)]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"step": 6, "rew')  # cut mid-line
    trim_jsonl(p, 3)
    assert [json.loads(l)["step"] for l in p.read_text().splitlines()] == [1, 2, 3]
    trim_jsonl(tmp_path / "missing.jsonl", 3)  # no file: no error


def row(run, ckpt, level, solve):
    return {"run": run, "model": "m", "checkpoint": ckpt, "level": level, "solve_rate": solve,
            "cell_accuracy": 0, "format_rate": 0, "mean_length": 0}


def read(p):
    return list(csv.DictReader(p.open()))


def test_write_csv_replaces_same_checkpoint_and_drops_broken_rows(tmp_path):
    p = tmp_path / "eval.csv"
    write_csv(p, [row("r", "checkpoint-50", 1, 0.1), row("r", "checkpoint-50", 2, 0.2)], ("r", "checkpoint-50"))
    write_csv(p, [row("r", "checkpoint-100", 1, 0.5)], ("r", "checkpoint-100"))
    assert len(read(p)) == 3
    with p.open("a") as f:
        f.write("r,m,checkpoint-150,1")  # half-written row from an old non-atomic write
    write_csv(p, [row("r", "checkpoint-50", 1, 0.9)], ("r", "checkpoint-50"))  # re-evaluation
    rows = read(p)
    assert [(r["checkpoint"], r["level"], r["solve_rate"]) for r in rows] == [
        ("checkpoint-100", "1", "0.5"), ("checkpoint-50", "1", "0.9")]
    assert list(rows[0]) == FIELDS and not (tmp_path / "eval.csv.tmp").exists()
