"""How well grading tells good answers from bad: the labelled samples graded with the real model, then
compared with the labeller's scores level by level.

Usage: python examples/grading_eval.py OUT_DIR [--runs N] [--set NAME]   grade N times (default 3), REAL MODEL
       python examples/grading_eval.py --analyze DIR [--set NAME]        only analyse graded databases in DIR

Grading reuses generate_label_samples.py: labels/samples.json (or labels/NAME/) holds public synthetic
material, fixed questions, answers and scores the labeller registered before any model saw them, so every
answer fits its question. Each graded run is appended to labels/eval-runs.jsonl, as generate_label_samples
always does (zhiqiu gate reads it). The report OUT_DIR/grading-report.md adds what exact agreement alone does
not show: the model's mean score at each human level (does it rise with answer quality), within-one-point
agreement, mean absolute error, rank correlation, the confusion matrix, answers scored two or more points
too high or too low, and how often the runs gave the same score.
One run of the 30 samples is about 30 grading calls plus a lesson per point: ¥0.25–0.27 per run on
deepseek-flash in October 2026; the default three runs cost ¥0.76 on 2026-10-24 (a Saturday, off-peak).
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_label_samples as labelling  # noqa: E402

from zhiqiu.clock import FixedClock  # noqa: E402
from zhiqiu.quality import label_template  # noqa: E402
from zhiqiu.store import Store  # noqa: E402

LEVELS = range(5)


def human_scores(samples: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    """(point, dimension) → the labeller's score, for samples with one item or several per dimension."""
    found = {}
    for sample in samples:
        if "labels" in sample:
            for dimension, label in sample["labels"].items():
                found[(sample["point"], dimension)] = label["my_score"]
        else:
            for item in sample["items"]:
                found[(sample["point"], item["dimension"])] = item["my_score"]
    return found


def graded(paths: list[Path], humans: dict[tuple[str, str], int]) -> list[list[dict[str, Any]]]:
    """For each run: (point, dimension, human, model) rows."""
    runs = []
    for path in paths:
        store = Store(path, FixedClock(date(2026, 10, 9)))
        try:
            runs.append([{"point": row["knowledge_point"], "dimension": row["dimension"],
                          "human": humans[(row["knowledge_point"], row["dimension"])], "model": row["model_score"]}
                         for row in label_template(store)])
        finally:
            store.close()
    return runs


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1  # ties share their mean rank
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return round(statistics.correlation(_ranks(xs), _ranks(ys)), 4)


def analyse(runs: list[list[dict[str, Any]]]) -> dict[str, Any]:
    rows = [row for run in runs for row in run]
    humans, models = [row["human"] for row in rows], [row["model"] for row in rows]
    diffs = [m - h for h, m in zip(humans, models)]
    by_level = {}
    for level in LEVELS:
        scores = [row["model"] for row in rows if row["human"] == level]
        if scores:
            by_level[level] = {"n": len(scores), "mean_model": round(statistics.fmean(scores), 2),
                               "exact": round(sum(s == level for s in scores) / len(scores), 4)}
    means = [by_level[level]["mean_model"] for level in sorted(by_level)]
    confusion = Counter((row["human"], row["model"]) for row in rows)
    per_item = defaultdict(list)
    for run in runs:
        for row in run:
            per_item[(row["point"], row["dimension"])].append(row["model"])
    stable = [len(set(scores)) == 1 for scores in per_item.values() if len(scores) == len(runs)]
    too_high = [row for row in rows if row["model"] - row["human"] >= 2]
    too_low = [row for row in rows if row["human"] - row["model"] >= 2]
    good = [row["model"] for row in rows if row["human"] >= 3]
    poor = [row["model"] for row in rows if row["human"] <= 1]
    return {
        "runs": len(runs), "items": len(runs[0]) if runs else 0, "graded": len(rows),
        "exact": round(sum(d == 0 for d in diffs) / len(rows), 4) if rows else None,
        "exact_per_run": [round(sum(r["model"] == r["human"] for r in run) / len(run), 4) for run in runs if run],
        "within_one": round(sum(abs(d) <= 1 for d in diffs) / len(rows), 4) if rows else None,
        "mae": round(statistics.fmean(abs(d) for d in diffs), 3) if rows else None,
        "bias": round(statistics.fmean(diffs), 3) if rows else None,
        "spearman": spearman(humans, models),
        "by_level": by_level, "monotonic": all(a < b for a, b in zip(means, means[1:])),
        "good_vs_poor": {"good_mean": round(statistics.fmean(good), 2) if good else None,
                         "poor_mean": round(statistics.fmean(poor), 2) if poor else None,
                         "poor_scored_3_plus": sum(score >= 3 for score in poor), "poor": len(poor),
                         "good_scored_1_minus": sum(score <= 1 for score in good), "good": len(good)},
        "too_high": too_high, "too_low": too_low,
        "stable_share": round(sum(stable) / len(stable), 4) if stable and len(runs) > 1 else None,
        "confusion": {f"{h}-{m}": count for (h, m), count in sorted(confusion.items())},
    }


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def render(data: dict[str, Any]) -> str:
    result, meta = data["analysis"], data["meta"]
    lines = [f"# 知秋评分区分度（{meta['date']}）", "",
             f"- 样本集 `{meta['set']}`：{result['items']} 条固定题目与答案，人工分在模型评分前登记；模型评分 {result['runs']} 次，"
             f"共 {result['graded']} 个评分", f"- 数据：{meta['dir']}", "",
             "## 总览", "", "| 指标 | 数值 |", "|---|---|",
             f"| 精确一致率 | {_pct(result['exact'])}（每次 {' / '.join(_pct(v) for v in result['exact_per_run'])}） |",
             f"| ±1 分以内 | {_pct(result['within_one'])} |",
             f"| 平均绝对误差 | {result['mae']} 分（0–4 分制） |",
             f"| 平均偏差（模型 − 人工） | {result['bias']:+} 分 |" if result["bias"] is not None else "| 平均偏差 | — |",
             f"| Spearman 等级相关 | {result['spearman']} |",
             f"| 模型平均分随人工分单调上升 | {'是' if result['monotonic'] else '否'} |",
             f"| 多次评分得分完全相同的题 | {_pct(result['stable_share'])} |", "",
             "## 按人工分档", "", "| 人工分 | 评分数（各次合计） | 模型平均分 | 该档精确一致 |", "|---|---|---|---|"]
    for level, row in result["by_level"].items():
        lines.append(f"| {level} | {row['n']} | {row['mean_model']} | {_pct(row['exact'])} |")
    # A level with only a question or two says little; the monotonic check above still counts it.
    thin = [f"{level} 分只有 {row['n'] // max(1, result['runs'])} 道题" for level, row in result["by_level"].items()
            if row["n"] // max(1, result["runs"]) < 3]
    if thin:
        lines += ["", f"注意：人工 {'、'.join(thin)}，这一档的平均分和一致率不可靠，“单调上升”也会受它影响。"]
    gp = result["good_vs_poor"]
    lines += ["", "## 好答与差答", "",
              f"- 人工 3–4 分的好答：模型平均 {gp['good_mean']} 分，其中被判 ≤1 分 {gp['good_scored_1_minus']} / {gp['good']}",
              f"- 人工 0–1 分的差答：模型平均 {gp['poor_mean']} 分，其中被判 ≥3 分 {gp['poor_scored_3_plus']} / {gp['poor']}",
              f"- 高判 2 分以上 {len(result['too_high'])} 个，低判 2 分以上 {len(result['too_low'])} 个"]
    lines += [f"  - 高判：{row['point']} · {row['dimension']}：人工 {row['human']}，模型 {row['model']}" for row in result["too_high"]]
    lines += [f"  - 低判：{row['point']} · {row['dimension']}：人工 {row['human']}，模型 {row['model']}" for row in result["too_low"]]
    lines += ["", "## 混淆矩阵（行：人工分，列：模型分）", "", "| 人工 \\ 模型 | 0 | 1 | 2 | 3 | 4 |", "|---|---|---|---|---|---|"]
    for human in LEVELS:
        cells = [str(result["confusion"].get(f"{human}-{model}", 0)) for model in LEVELS]
        lines.append(f"| {human} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def report(directory: Path, set_name: str | None, out: Path) -> dict[str, Any]:
    root = labelling.ROOT / set_name if set_name else labelling.ROOT
    samples = json.loads((root / "samples.json").read_text(encoding="utf-8"))
    paths = [path for path in labelling.db_paths(directory, 9) if path.exists()]
    if not paths:
        raise SystemExit(f"{directory} 里没有评分数据库")
    data = {"meta": {"set": set_name or "labels", "dir": str(directory), "date": datetime.now().date().isoformat()},
            "analysis": analyse(graded(paths, human_scores(samples)))}
    (out / "grading-report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "grading-report.md").write_text(render(data), encoding="utf-8")
    return data


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    set_name = args[args.index("--set") + 1] if "--set" in args else None
    if "--analyze" in args:
        directory = Path(args[args.index("--analyze") + 1]).resolve()
        data = report(directory, set_name, directory)
    else:
        out = Path(args[0]).resolve()
        runs = int(args[args.index("--runs") + 1]) if "--runs" in args else 3
        root = labelling.ROOT / set_name if set_name else labelling.ROOT
        labelling.main(root=root, runs=runs, out=out)
        data = report(out, set_name, out)
    print(json.dumps({k: v for k, v in data["analysis"].items() if k not in ("too_high", "too_low", "confusion")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
