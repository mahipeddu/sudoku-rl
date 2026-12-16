"""Prompt template and answer parser.

The prompt is a plain-text (base-model) template that ends with an opened ` <reasoning>` tag.
Plain-text tags are used because `<think>` is a special token in Qwen3 that the base models never emit.
Completions are expected to look like: `reasoning </reasoning>\n<answer>\n...\n</answer>`.
"""
import re

from src.sudoku import BOXES, Grid, to_text

TEMPLATE = """A conversation between User and Assistant. The User gives a Sudoku puzzle and the Assistant solves it. The Assistant first thinks about the reasoning process step by step and then gives the final answer. The reasoning is enclosed in <reasoning> </reasoning> tags and the answer in <answer> </answer> tags.

User: Solve this {n}x{n} Sudoku. Fill every 0 with a digit from 1 to {n} so that each row, each column and each box ({br} rows x {bc} columns) contains every digit from 1 to {n} exactly once. Do not change the given digits.

Puzzle:
{grid}

Give the completed grid inside <answer> </answer> tags, one row per line, digits separated by spaces.
Assistant: <reasoning>"""

STOP = ["</answer>"]  # generation stops after the first answer block (eval and training)
MAX_TOKENS = 1024  # max completion length, shared by evaluation and training
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)


def build_prompt(puzzle: Grid) -> str:
    n = len(puzzle)
    br, bc = BOXES[n]
    return TEMPLATE.format(n=n, br=br, bc=bc, grid=to_text(puzzle))


def cell_offsets(puzzle: Grid) -> dict[tuple[int, int], int]:
    """Character offset in build_prompt(puzzle) of every cell's digit."""
    prompt, grid = build_prompt(puzzle), to_text(puzzle)
    start = prompt.index("Puzzle:\n" + grid) + len("Puzzle:\n")
    n = len(puzzle)
    return {(r, c): start + r * (2 * n) + 2 * c for r in range(n) for c in range(n)}


def parse_answer(completion: str, n: int) -> Grid | None:
    """Grid from the last <answer> block, or None if missing or malformed."""
    try:
        blocks = _ANSWER.findall(completion)
        if not blocks:
            return None
        lines = [ln.split() for ln in blocks[-1].strip().splitlines() if ln.strip()]
        if len(lines) != n or any(len(ln) != n for ln in lines):
            return None
        if not all(t.isdigit() and 1 <= int(t) <= n for ln in lines for t in ln):
            return None
        return [[int(t) for t in ln] for ln in lines]
    except Exception:
        return None


def has_format(completion: str, n: int) -> bool:
    """`</reasoning>` precedes a well-shaped <answer> block."""
    try:
        end = completion.find("</reasoning>")
        return 0 <= end < completion.rfind("<answer>") and parse_answer(completion, n) is not None
    except Exception:
        return False
