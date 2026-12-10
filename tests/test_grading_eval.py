"""examples/grading_eval.py: the discrimination figures computed from human and model scores."""
import importlib.util
import sys
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load():
    sys.path.insert(0, str(EXAMPLES))
    spec = importlib.util.spec_from_file_location("grading_eval", EXAMPLES / "grading_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(pairs):
    return [{"point": f"p{i}", "dimension": "concept", "human": h, "model": m} for i, (h, m) in enumerate(pairs)]


def test_levels_errors_and_stability():
    grading = load()
    first = rows([(0, 0), (1, 1), (2, 4), (3, 3), (4, 4), (4, 1)])
    second = rows([(0, 0), (1, 2), (2, 2), (3, 3), (4, 4), (4, 1)])
    result = grading.analyse([first, second])
    assert result["graded"] == 12 and result["exact"] == round(8 / 12, 4)
    assert result["exact_per_run"] == [round(4 / 6, 4), round(4 / 6, 4)]
    assert result["by_level"][4] == {"n": 4, "mean_model": 2.5, "exact": 0.5}
    assert [row["human"] for row in result["too_high"]] == [2] and len(result["too_low"]) == 2
    assert result["good_vs_poor"]["good_scored_1_minus"] == 2 and result["good_vs_poor"]["poor_scored_3_plus"] == 0
    assert result["stable_share"] == round(4 / 6, 4)
    assert result["confusion"]["4-1"] == 2
    assert not result["monotonic"]  # level 3 averages 3, level 4 only 2.5


def test_spearman_handles_ties_and_flat_input():
    grading = load()
    assert grading.spearman([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
    assert grading.spearman([0, 0, 1, 1], [1, 1, 0, 0]) == -1.0
    assert grading.spearman([2, 2, 2], [0, 1, 2]) is None


def test_the_report_renders_every_section():
    grading = load()
    data = {"meta": {"set": "labels", "dir": "x", "date": "2026-10-24"},
            "analysis": grading.analyse([rows([(0, 0), (2, 3), (4, 4)])])}
    text = grading.render(data)
    assert "| 精确一致率 |" in text and "## 按人工分档" in text and "| 4 | 0 | 0 | 0 | 0 | 1 |" in text
