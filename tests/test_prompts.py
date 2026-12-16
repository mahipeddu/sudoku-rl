from src.prompts import build_prompt, cell_offsets, has_format, parse_answer

PUZ = [[1, 0, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
GOOD = " the blank is 2 </reasoning>\n<answer>\n1 2 3 4\n3 4 1 2\n2 1 4 3\n4 3 2 1\n</answer>"


def test_prompt_contains_grid():
    p = build_prompt(PUZ)
    assert "1 0 3 4\n3 4 1 2" in p and p.endswith(" <reasoning>") and "2 rows x 2 columns" in p
    assert "2 rows x 3 columns" in build_prompt([[0] * 6 for _ in range(6)])


def test_cell_offsets():
    p = build_prompt(PUZ)
    for (r, c), i in cell_offsets(PUZ).items():
        assert p[i] == str(PUZ[r][c])


def test_parse_good():
    assert parse_answer(GOOD, 4) == [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
    assert has_format(GOOD, 4)


def test_parse_uses_last_answer():
    text = "<answer>\n9 9\n</answer>" + GOOD
    assert parse_answer(text, 4) is not None


def test_parse_malformed():
    bad = [
        "", "no tags", "<answer>", "<answer></answer>",
        "<answer>\n1 2 3\n3 4 1 2\n2 1 4 3\n4 3 2 1\n</answer>",       # short row
        "<answer>\n1 2 3 4\n3 4 1 2\n2 1 4 3\n</answer>",               # missing row
        "<answer>\n1 2 3 5\n3 4 1 2\n2 1 4 3\n4 3 2 1\n</answer>",       # digit out of range
        "<answer>\n1 x 3 4\n3 4 1 2\n2 1 4 3\n4 3 2 1\n</answer>",       # non-digit
        "<answer>\n0 2 3 4\n3 4 1 2\n2 1 4 3\n4 3 2 1\n</answer>",       # zero left
        None,
    ]
    for b in bad:
        assert parse_answer(b, 4) is None
        assert not has_format(b, 4)


def test_format_needs_reasoning_close():
    assert not has_format(GOOD.replace("</reasoning>", ""), 4)
    assert not has_format(GOOD.replace("</reasoning>", "</think>"), 4)
    assert parse_answer(GOOD.replace("</reasoning>", ""), 4) is not None

