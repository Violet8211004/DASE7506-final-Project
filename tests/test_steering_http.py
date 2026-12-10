"""27: the page's two inputs while a turn runs, through the real workbench and server."""
import threading
import time
from datetime import date

import pytest

from zhiqiu.agent import ChatAgent
from zhiqiu.clock import FixedClock
from zhiqiu.dashboard import DashboardServer
from zhiqiu.runtime import LearningRuntime
from zhiqiu.webio import Workbench

from test_agent import ChatModel, say
from test_toolloop import QuerySearch
from test_workbench_http import call


class GatedModel(ChatModel):
    """Holds its first round until the test opens the gate, so input can arrive while the turn runs."""

    def __init__(self, rounds):
        super().__init__(rounds)
        self.gate = threading.Event()
        self.calls = 0

    def tool_round(self, request, messages, tools, tool_choice="auto", timeout_s=60):
        self.calls += 1
        if self.calls == 1:
            assert self.gate.wait(10)
        return super().tool_round(request, messages, tools, tool_choice, timeout_s)


@pytest.fixture()
def gated(tmp_path):
    model = GatedModel([say("草稿回答"), say("按调整后的回答"), say("排队那条的回答")])
    search = QuerySearch([])

    def make_agent(store, io):
        return ChatAgent(store, LearningRuntime(store, model, search, search), io)
    bench = Workbench(tmp_path / "state.sqlite", make_agent, clock=FixedClock(date(2026, 10, 15)),
                      background_after=None)
    bench.start()
    server = DashboardServer(tmp_path / "state.sqlite", port=0, workbench=bench)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    yield server, bench, model
    model.gate.set()
    server.shutdown()
    server.server_close()
    assert bench.close()


def wait_for(check, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("timed out")


def test_adjust_and_queue_while_a_turn_runs(gated):
    server, bench, model = gated
    status, body = call(server, "/api/chat/input", "POST", {"text": "调整", "mode": "steer", "run_id": "none",
                                                            "instruction_id": "steer-norun-1"})
    assert status == 409 and body["reason"] == "no_run"
    status, body = call(server, "/api/chat/input", "POST", {"text": "举个例子", "mode": "queue",
                                                            "instruction_id": "first-input-1"})
    assert status == 202 and body["status"] == "started"
    run_id = wait_for(lambda: bench.run_id)
    steer = {"text": "换成 Java", "mode": "steer", "run_id": run_id, "instruction_id": "steer-http-01"}
    status, body = call(server, "/api/chat/input", "POST", steer)
    assert status == 202 and body["status"] == "pending"
    status, again = call(server, "/api/chat/input", "POST", steer)
    assert status == 200 and again["duplicate"]  # a retried POST is the same adjustment
    status, queued = call(server, "/api/chat/input", "POST", {"text": "再讲讲泛型", "mode": "queue",
                                                              "instruction_id": "queued-http-1"})
    assert status == 202 and queued["status"] == "queued"
    model.gate.set()
    wait_for(lambda: not bench.busy and model.calls >= 3)
    status, inputs = call(server, "/api/chat/inputs")
    states = {row["instruction_id"]: (row["mode"], row["status"]) for row in inputs["inputs"]}
    # The refusal is on record too: received and refused, never accepted and lost.
    assert states == {"steer-norun-1": ("steer", "rejected"), "steer-http-01": ("steer", "applied"),
                      "queued-http-1": ("queue", "started")}
    said = [event["text"] for event in bench.io.events(0) if event["kind"] == "say"]
    assert "按调整后的回答" in said and "排队那条的回答" in said and "草稿回答" not in said
    # The queued message was a turn of its own, after the adjusted one.
    users = [event for event in bench.io.events(0) if event["kind"] == "user"]
    assert [event["text"] for event in users] == ["举个例子", "再讲讲泛型"]
    assert users[1].get("instruction_id") == "queued-http-1"
    status, body = call(server, "/api/chat/input", "POST", {"text": "晚到的调整", "mode": "steer", "run_id": run_id})
    assert status == 409 and body["reason"] == "no_run"


def test_a_bad_mode_or_id_is_refused(gated):
    server, bench, model = gated
    status, body = call(server, "/api/chat/input", "POST", {"text": "x", "mode": "later"})
    assert status == 400
    status, body = call(server, "/api/chat/input", "POST", {"text": "x", "mode": "queue", "instruction_id": "a b"})
    assert status == 400 and "instruction_id" in body["error"]
