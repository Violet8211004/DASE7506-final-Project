"""examples/bench.py runs its scenarios end to end with scripted models and writes a report."""
import importlib.util
import json
from pathlib import Path

from zhiqiu.runtime import LearningRuntime

from test_agent import ChatModel, say, tool
from test_scenarios import Audited

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load_bench():
    spec = importlib.util.spec_from_file_location("bench", EXAMPLES / "bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BenchModel(Audited, ChatModel):
    def classify_turn(self, question, text):
        self._audit("classify_turn")
        return {"kind": "answer", "reason": "脚本"}

    def tool_round(self, request, messages, tools, tool_choice="auto", timeout_s=60):
        self._audit(request.stage)
        return super().tool_round(request, messages, tools, tool_choice, timeout_s)


def test_bench_runs_learn_review_and_chat_into_one_report(tmp_path):
    bench = load_bench()
    model = BenchModel([tool("zhiqiu_status"), say("今天没有到期复习。"), say("强缓存不发请求，协商缓存要问服务器。"),
                        say("没有可用的搜索。")])

    def make_runtime(store):
        model.store = store
        return LearningRuntime(store, model)

    data = bench.run(tmp_path, {"learn", "review", "chat"}, 2, False, make_runtime)
    assert [row["result"] for row in data["scenarios"]["learn"]["topics"]] == ["outcome", "outcome"]
    assert [row["result"] for row in data["scenarios"]["review"]["reviews"]] == ["outcome", "outcome"]
    assert len(data["scenarios"]["chat"]["turns"]) == 3
    assert len(data["flows"]["flow:learn"]) == 2 and len(data["flows"]["flow:review"]) == 2
    assert all(row["llm_calls"] > 0 for row in data["flows"]["flow:learn"])
    assert [row["kind"] for row in data["attempts"]] == ["first", "first", "review", "review"]
    assert data["contracts"]["passed"]
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| flow:learn | 2 |" in report and "## 按阶段" in report and "| grade |" in report
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["meta"]["topics"] == 2


def test_bench_never_reuses_a_database(tmp_path):
    bench = load_bench()
    (tmp_path / "state.sqlite").write_bytes(b"")
    try:
        bench.run(tmp_path, {"learn"}, 1, False, lambda store: None)
    except SystemExit as exc:
        assert "已存在" in str(exc)
    else:
        raise AssertionError("an existing database must stop the bench")
