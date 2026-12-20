"""9x9 test set and evaluation: patches src.sudoku for 3x3 boxes and levels L7-L9.
  python x9.py gen OUT            build the 9x9 test set (L7: 5, L8: 20, L9: 40 blanks; 200 each, seed 4321)
  python x9.py eval <evaluate.py args>   run src.evaluate with 9x9 grids enabled
Run from the sudoku-rl folder (it imports src.*)."""
import sys
sys.path.insert(0, ".")
from src import sudoku

sudoku.BOXES[9] = (3, 3)  # same dict object that prompts.py and rule_fraction() use
LEVELS_9 = {7: (9, 5, 5), 8: (9, 20, 20), 9: (9, 40, 40)}

if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "gen":
        sudoku.LEVELS.clear(); sudoku.LEVELS.update(LEVELS_9)
        rows = sudoku.make_test_set(4321, 200)
        sudoku.save_jsonl(rows, rest[0])
        print(f"wrote {len(rows)} puzzles to {rest[0]}")
    elif mode == "eval":
        import runpy
        sys.argv = ["src.evaluate"] + rest
        runpy.run_module("src.evaluate", run_name="__main__")
