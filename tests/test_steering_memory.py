"""27: steering a running turn, the global memory change log, compaction that keeps facts and constraints,
and episodic memory of plain chat."""
import json

import pytest

from zhiqiu import episodes
from zhiqiu.conversations import Conversations
from zhiqiu.memory import MemoryService, global_revision, state_at
from zhiqiu.steering import SteerBox, SteerRejected
from zhiqiu.store import Store

from test_agent import ChatModel, make_agent, say, tool
from test_chat_context import SummaryModel, budget, fill


class HookModel(ChatModel):
    """ChatModel that runs a hook before answering a given round (1-based), e.g. to send an adjustment."""

    def __init__(self, rounds, hooks=None, closing="（收尾回答）"):
        super().__init__(rounds, closing)
        self.hooks = dict(hooks or {})
        self.calls = 0

    def tool_round(self, request, messages, tools, tool_choice="auto", timeout_s=60):
        self.calls += 1
        if self.calls in self.hooks:
            self.hooks[self.calls]()
        return super().tool_round(request, messages, tools, tool_choice, timeout_s)


def steered_agent(tmp_path, rounds, hooks):
    store, _, io, agent = make_agent(tmp_path, [])
    model = HookModel(rounds, hooks)
    agent.service.model = model
    box = SteerBox(tmp_path / "state.sqlite", emit=lambda kind, **data: events.append((kind, data)))
    events = []
    agent.steering = box
    return store, model, io, agent, box, events


def program(messages, marker):
    """The program's appended messages carrying `marker` (the system rules mention the markers too)."""
    return [m for m in messages if m["role"] == "user" and marker in (m.get("content") or "")]


def kinds(store, agent):
    return [(m["role"], m["kind"]) for m in Conversations(store).messages(agent.conversation_id)]


# ----- steering ----------------------------------------------------------------------------------------


def test_an_adjustment_joins_after_the_whole_tool_batch_and_the_task_goes_on(tmp_path):
    sent = {}

    def adjust():
        sent.update(agent.steering.add("别写文件了，只总结", agent.run_id, agent.conversation_id, "steer-0001"))
    two_calls = {"calls": tool("zhiqiu_status", {}, "c1")["calls"] + tool("zhiqiu_status", {}, "c2")["calls"]}
    store, model, io, agent, box, events = steered_agent(tmp_path, [two_calls, say("好的，只总结。")], {1: adjust})
    agent.handle("看看状态，然后写个文件")
    assert sent["status"] == "pending"
    messages = model.seen[1][1]
    # Both tool results first, each paired with its own call id, then the adjustment, never in between.
    tail = [(m["role"], m.get("tool_call_id")) for m in messages[-3:]]
    assert tail == [("tool", "c1"), ("tool", "c2"), ("user", None)]
    assert "别写文件了，只总结" in messages[-1]["content"] and "不要重做" in messages[-1]["content"]
    assert kinds(store, agent) == [("user", "chat"), ("user", "steer"), ("assistant", "chat")]
    row = store.db.execute("SELECT status,applied_round,message_id FROM chat_inputs WHERE id='steer-0001'").fetchone()
    assert row["status"] == "applied" and row["applied_round"] == 2 and row["message_id"]
    run = store.db.execute("SELECT status,accepting,end_reason FROM chat_runs").fetchone()
    assert tuple(run) == ("finished", 0, "done")
    # The same rounds: the adjustment did not start a new loop or reset the count.
    assert len(model.seen) == 2
    facts = [tuple(r) for r in store.db.execute("SELECT tool_call_id,status,round FROM tool_events ORDER BY rowid")]
    assert facts == [("c1", "ok", 1), ("c2", "ok", 1)]
    assert [data["status"] for kind, data in events if kind == "steer"] == ["pending", "applied"]


def test_an_answer_without_tools_is_checked_for_adjustments_before_the_task_ends(tmp_path):
    def adjust():
        agent.steering.add("用 Java 举例", agent.run_id, agent.conversation_id, "steer-0002")
    store, model, io, agent, box, _ = steered_agent(tmp_path, [say("这是 Python 的例子"), say("这是 Java 的例子")],
                                                    {1: adjust})
    agent.handle("举个例子")
    second = model.seen[1][1]
    assert second[-2] == {"role": "assistant", "content": "这是 Python 的例子"}
    assert "用 Java 举例" in second[-1]["content"]
    replies = [m["content"] for m in Conversations(store).messages(agent.conversation_id) if m["role"] == "assistant"]
    assert replies == ["这是 Java 的例子"]
    assert any("上一版回答不作数" in line for line in io.said)


def test_no_round_left_means_the_adjustment_is_refused_and_said_not_stretched(tmp_path):
    def adjust():
        agent.steering.add("再查一下", agent.run_id, agent.conversation_id, "steer-0003")
    store, model, io, agent, box, _ = steered_agent(tmp_path, [say("答完了")], {1: adjust})
    agent.max_rounds = 1
    agent.handle("问个问题")
    assert len(model.seen) == 1
    row = store.db.execute("SELECT status,reason FROM chat_inputs WHERE id='steer-0003'").fetchone()
    assert tuple(row) == ("rejected", "max_rounds")
    assert any("没有应用" in line and "再查一下" in line for line in io.said)


def test_an_adjustment_never_rides_past_a_proposal(tmp_path):
    def adjust():
        agent.steering.add("顺便讲讲 B 树", agent.run_id, agent.conversation_id, "steer-0004")
    store, model, io, agent, box, _ = steered_agent(
        tmp_path, [tool("propose_review", {"reason": "到期了"})], {1: adjust})
    agent.handle("复习一下")
    row = store.db.execute("SELECT status,reason FROM chat_inputs WHERE id='steer-0004'").fetchone()
    assert tuple(row) == ("rejected", "proposal")


def test_a_finished_or_ending_run_refuses_adjustments_and_a_retry_is_the_same_input(tmp_path):
    store = Store(tmp_path / "state.sqlite")
    conversation = Conversations(store).open_today()
    store.db.execute("INSERT INTO chat_runs(id,conversation_id,status,started_at) VALUES('r1',?, 'running','t')",
                     (conversation["id"],))
    box = SteerBox(tmp_path / "state.sqlite")
    box.begin("r1", conversation["id"])
    first = box.add("改成要点", "r1", conversation["id"], "steer-0005")
    again = box.add("改成要点", "r1", conversation["id"], "steer-0005")
    assert first["status"] == "pending" and again["duplicate"] and again["status"] == "pending"
    assert [item.id for item in box.take("r1", final=True)] == ["steer-0005"]
    assert box.take("r1", final=True) == [] and box.run_id is None  # the last look closed it
    with pytest.raises(SteerRejected) as refused:
        box.add("还有一条", "r1", conversation["id"], "steer-0006")
    assert refused.value.reason == "closing"
    box.finish("r1", "finished")
    with pytest.raises(SteerRejected) as gone:
        box.add("又一条", "r1", conversation["id"], "steer-0007")
    assert gone.value.reason == "no_run"
    # Refusals are recorded too, so nothing was accepted and then silently dropped.
    statuses = dict(store.db.execute("SELECT id,status FROM chat_inputs").fetchall())
    assert statuses == {"steer-0005": "pending", "steer-0006": "rejected", "steer-0007": "rejected"}
    box.close()


def test_a_restart_refuses_what_was_never_applied_and_replays_nothing(tmp_path):
    store = Store(tmp_path / "state.sqlite")
    conversation = Conversations(store).open_today()
    store.db.execute("INSERT INTO chat_runs(id,conversation_id,status,started_at) VALUES('r1',?,'running','t')",
                     (conversation["id"],))
    box = SteerBox(tmp_path / "state.sqlite")
    box.begin("r1", conversation["id"])
    box.add("一条调整", "r1", conversation["id"], "steer-0008")
    box.close()
    after = SteerBox(tmp_path / "state.sqlite")
    assert after.recover() == 1
    assert store.db.execute("SELECT status,reason FROM chat_inputs").fetchone()[:] == ("rejected", "restart")
    assert store.db.execute("SELECT status FROM chat_runs").fetchone()[0] == "interrupted"
    after.close()


def test_tool_facts_say_not_run_and_keep_references_instead_of_bodies(tmp_path):
    store, model, io, agent = make_agent(tmp_path, [
        {"calls": tool("read_file", {"path": "rbtree.md"}, "r1")["calls"]
         + tool("propose_review", {}, "p1")["calls"] + tool("zhiqiu_status", {}, "s1")["calls"]}])
    agent.handle("读一下笔记")
    rows = {row["tool_call_id"]: dict(row) for row in store.db.execute("SELECT * FROM tool_events")}
    assert rows["r1"]["status"] == "ok" and rows["r1"]["result_ref"] == "rbtree.md" and rows["r1"]["result_text"] == ""
    assert rows["s1"]["status"] == "not_run"  # the proposal stopped the batch: planned, never done
    assert all(row["audit_id"] for key, row in rows.items() if key != "s1")


# ----- the global memories: snapshot, then appended changes --------------------------------------------


def test_an_older_conversation_gets_a_change_appended_once_and_its_prefix_kept(tmp_path):
    store, model, io, agent = make_agent(tmp_path, [])
    memory = MemoryService(store)
    memory.set_semantic("pref.language", "Python", "test")
    agent.new()
    agent.handle("第一句")
    first_system = model.seen[-1][1][0]["content"]
    assert "pref.language: Python" in first_system
    memory.set_semantic("pref.language", "Java", "test")
    agent.handle("第二句")
    sent = model.seen[-1][1]
    assert sent[0]["content"] == first_system  # the frozen prefix is not rewritten
    updates = program(sent, "运行时记忆更新")
    assert len(updates) == 1 and "Java" in updates[0]["content"] and "旧值“Python”失效" in updates[0]["content"]
    agent.handle("第三句")
    assert len(program(model.seen[-1][1], "运行时记忆更新")) == 1  # not again
    conversation = Conversations(store).get(agent.conversation_id)
    assert conversation["synced_revision"] == global_revision(store.db) and conversation["snapshot_revision"] < \
        conversation["synced_revision"]
    memory.delete_semantic("pref.language")
    agent.handle("第四句")
    assert any("已删除" in m["content"] for m in program(model.seen[-1][1], "运行时记忆更新"))
    agent.new()
    agent.handle("新对话")
    fresh = model.seen[-1][1]
    assert "pref.language" not in fresh[0]["content"] and not program(fresh, "运行时记忆更新")


def test_a_conversation_from_before_27_is_compared_with_the_memories_now(tmp_path):
    store, model, io, agent = make_agent(tmp_path, [])
    MemoryService(store).set_semantic("pref.style", "先结论", "test")
    store.db.execute("""UPDATE conversations SET memory_snapshot_json=?,snapshot_revision=NULL,synced_revision=NULL
        WHERE id=?""", (json.dumps([{"key": "pref.style", "content": "先例子"}], ensure_ascii=False),
                        agent.conversation_id))
    agent.handle("你好")
    update = program(model.seen[-1][1], "运行时记忆更新")
    assert len(update) == 1 and "先结论" in update[0]["content"] and "先例子" in update[0]["content"]


def test_the_change_log_replays_to_the_state_of_any_revision(tmp_path):
    store = Store(tmp_path / "state.sqlite")
    memory = MemoryService(store)
    memory.set_semantic("pref.a", "1", "t")
    one = memory.revision()
    memory.set_semantic("pref.a", "2", "t")
    memory.set_semantic("pref.a", "2", "other source")  # same content: no new revision
    memory.set_semantic("pref.b", "x", "t")
    memory.delete_semantic("pref.a")
    assert state_at(store.db, one) == {"pref.a": "1"}
    assert state_at(store.db, memory.revision()) == {"pref.b": "x"}
    assert memory.revision() == one + 3


def test_migration_numbers_the_current_memories_as_a_baseline(tmp_path):
    path = tmp_path / "state.sqlite"
    store = Store(path)
    MemoryService(store).set_semantic("pref.old", "旧偏好", "t")
    store.db.executescript("""DELETE FROM memory_changes; DROP TABLE episode_sources; DROP TABLE chat_episodes;
        DROP TABLE chat_memory_jobs; DROP TABLE session_constraints; DROP TABLE tool_events; DROP TABLE chat_inputs;
        DROP TABLE chat_runs; ALTER TABLE conversations DROP COLUMN snapshot_revision;
        ALTER TABLE conversations DROP COLUMN synced_revision; ALTER TABLE conversations DROP COLUMN
        constraints_snapshot_json; ALTER TABLE conversations DROP COLUMN episodes_checked_seq;
        ALTER TABLE chat_summaries DROP COLUMN memory_revision; PRAGMA user_version=26;""")
    store.close()
    reopened = Store(path)
    assert reopened.db.execute("PRAGMA user_version").fetchone()[0] == 27
    assert state_at(reopened.db, global_revision(reopened.db)) == {"pref.old": "旧偏好"}


# ----- compaction ------------------------------------------------------------------------------------


class RecordingSummary(SummaryModel):
    def summarize_chat(self, previous, items):
        self.items = items
        return super().summarize_chat(previous, items)


def test_compaction_moves_the_snapshot_to_one_revision_and_never_brings_an_old_value_back(tmp_path):
    store, _, io, agent = make_agent(tmp_path, [])
    memory = MemoryService(store)
    memory.set_semantic("pref.language", "Python", "test")
    agent.new()
    model = RecordingSummary()
    agent.service.model = model
    fill(store, agent.conversation_id, 8)
    memory.set_semantic("pref.language", "Java", "test")
    agent.handle("一句")  # appends the change
    fill(store, agent.conversation_id, 6)
    agent.compact()
    conversation = Conversations(store).get(agent.conversation_id)
    assert conversation["snapshot_revision"] == conversation["synced_revision"] == memory.revision()
    assert json.loads(conversation["memory_snapshot_json"]) == [{"key": "pref.language", "content": "Java"}]
    summary = Conversations(store).latest_summary(agent.conversation_id)
    assert summary["memory_revision"] == memory.revision()
    agent.handle("再一句")
    assert "pref.language: Java" in model.seen[-1][1][0]["content"]
    # The cut is at a turn boundary: what was folded ends with an answer, what stays starts with the user.
    assert model.items[-1]["role"] == "assistant"


def test_the_summary_reads_tool_calls_with_their_real_status(tmp_path):
    store, model, io, agent = make_agent(tmp_path, [
        {"calls": tool("zhiqiu_status", {}, "a")["calls"] + tool("no_such_tool", {}, "b")["calls"]},
        {"calls": tool("read_file", {"path": "rbtree.md"}, "c")["calls"]}, say("查完了")])
    agent.handle("查一下")
    summarizer = RecordingSummary()
    agent.service.model = summarizer
    fill(store, agent.conversation_id, 8)
    agent.compact()
    with_tools = [item for item in summarizer.items if item.get("tools")]
    calls = with_tools[0]["tools"]
    assert [call["status"] for call in calls] == ["ok", "error", "ok"]
    # The file is referenced, its text not copied into the summary input.
    assert calls[2]["ref"] == "rbtree.md" and "可按 ref 重新读取" in calls[2]["result"]


def test_a_constraint_needs_the_users_words_and_survives_compaction_beside_the_summary(tmp_path):
    store, model, io, agent = make_agent(tmp_path, [
        tool("note_session_constraint", {"content": "只用 Python 举例", "quote": "知秋说的话"}, "x"),
        tool("note_session_constraint", {"content": "只用 Python 举例", "quote": "这段对话里只用 Python"}, "y"),
        say("好的，这段对话只用 Python。")])
    agent.handle("这段对话里只用 Python 举例吧")
    replies = [m["content"] for m in model.seen[1][1] if m.get("role") == "tool"]
    assert "原话" in replies[0]
    active = Conversations(store).constraints(agent.conversation_id)
    assert [row["content"] for row in active] == ["只用 Python 举例"]
    agent.service.model = RecordingSummary()
    fill(store, agent.conversation_id, 8)
    agent.compact()
    agent.handle("下一句")
    system = agent.service.model.seen[-1][1][0]["content"]
    assert "本段对话的约束" in system and "只用 Python 举例" in system
    # A global preference saying otherwise does not lift it.
    assert "优先于全局偏好" in system


# ----- episodic memory of plain chat -------------------------------------------------------------------


class Extractor:
    """Stands in for the runtime: answers chat_episode with scripted operations built from the batch."""

    def __init__(self, build):
        self.build = build
        self.inputs = []

    def _invoke(self, task, legacy):
        assert task.stage == "chat_episode"
        data = json.loads(task.current_input)
        self.inputs.append(data)
        return self.build(data)


def talk(store, conversation_id, lines):
    chats = Conversations(store)
    for line in lines:
        chats.add_message(conversation_id, "user", "chat", line)
        chats.add_message(conversation_id, "assistant", "chat", f"知秋：可以考虑投递（回复 {line[:4]}）")


def test_episodes_are_checked_against_their_sources_and_the_cursor_moves_with_them(tmp_path):
    store = Store(tmp_path / "state.sqlite")
    conversation = Conversations(store).open_today()["id"]
    talk(store, conversation, ["第一次面试收到了 offer，我决定不去", "准备明天投递字节", "今天天气不错", "随便聊聊"])
    assert episodes.schedule(store, conversation) is not None

    def build(data):
        user = [m for m in data["messages"] if m["role"] == "user"]
        bot = [m for m in data["messages"] if m["role"] == "assistant"]
        return {"operations": [
            {"op": "add", "summary": "第一次面试收到 offer，决定不去", "event_status": "decided",
             "sources": [{"message_id": user[0]["id"], "quote": "第一次面试收到了 offer"}]},
            {"op": "add", "summary": "计划明天投递字节", "event_status": "planned",
             "sources": [{"message_id": user[1]["id"], "quote": "准备明天投递字节"}]},
            # A quote the message does not hold, and the assistant's suggestion as a source: both dropped.
            {"op": "add", "summary": "已投递字节", "event_status": "happened",
             "sources": [{"message_id": user[1]["id"], "quote": "已经投递"}]},
            {"op": "add", "summary": "用户决定投递", "event_status": "decided",
             "sources": [{"message_id": bot[0]["id"], "quote": "可以考虑投递"}]},
            {"op": "add", "summary": "工具证实", "event_status": "happened", "source_type": "tool_verified",
             "sources": [{"message_id": user[2]["id"], "quote": "今天天气不错"}]}]}
    results = episodes.process(store, Extractor(build))
    assert results[0]["status"] == "complete" and results[0]["saved"] == 3
    rows = {row["summary"]: dict(row) for row in store.db.execute("SELECT * FROM chat_episodes")}
    assert set(rows) == {"第一次面试收到 offer，决定不去", "计划明天投递字节", "工具证实"}
    assert rows["计划明天投递字节"]["event_status"] == "planned"
    # The program decides where a fact came from: no tool confirmed it, whatever the model said.
    assert rows["工具证实"]["source_type"] == "user_stated"
    job = store.db.execute("SELECT status,saved,error FROM chat_memory_jobs").fetchone()
    assert job["status"] == "complete" and "引用不在" in job["error"] and "用户自己的消息" in job["error"]
    upto = store.db.execute("SELECT MAX(seq) FROM conversation_messages").fetchone()[0]
    assert Conversations(store).get(conversation)["episodes_checked_seq"] == upto
    # Nothing new: no batch, and the same batch is never extracted twice.
    assert episodes.schedule(store, conversation) is None and episodes.process(store, Extractor(build)) == []


def test_saving_nothing_is_fine_and_a_failure_stays_to_be_tried_again(tmp_path):
    store = Store(tmp_path / "state.sqlite")
    conversation = Conversations(store).open_today()["id"]
    talk(store, conversation, ["一", "二", "三", "四"])
    episodes.schedule(store, conversation)

    def broken(data):
        raise ValueError("模型没回 JSON")
    assert episodes.process(store, Extractor(broken))[0]["status"] == "error"
    assert Conversations(store).get(conversation)["episodes_checked_seq"] == 0
    assert episodes.process(store, Extractor(lambda data: {"operations": []}))[0]["saved"] == 0
    assert Conversations(store).get(conversation)["episodes_checked_seq"] > 0
    assert store.db.execute("SELECT COUNT(*) FROM chat_memory_jobs").fetchone()[0] == 1


def test_a_correction_revises_the_episode_keeping_the_chain(tmp_path):
    store = Store(tmp_path / "state.sqlite")
    chats = Conversations(store)
    first = chats.open_today()["id"]
    talk(store, first, ["腾讯面试收到 offer", "二", "三", "四"])
    episodes.schedule(store, first)
    episodes.process(store, Extractor(lambda data: {"operations": [
        {"op": "add", "summary": "腾讯面试收到 offer", "event_status": "happened",
         "sources": [{"message_id": data["messages"][0]["id"], "quote": "腾讯面试收到 offer"}]}]}))
    second = chats.start_new()["id"]
    talk(store, second, ["纠正一下，收到 offer 的是阿里面试，不是腾讯", "二", "三", "四"])
    episodes.schedule(store, second)

    def revise(data):
        assert [item["summary"] for item in data["existing"]] == ["腾讯面试收到 offer"]
        return {"operations": [{"op": "revise", "target_id": data["existing"][0]["id"],
                                "summary": "阿里面试收到 offer", "event_status": "happened",
                                "sources": [{"message_id": data["messages"][0]["id"], "quote": "收到 offer 的是阿里面试"}]}]}
    episodes.process(store, Extractor(revise))
    rows = [dict(row) for row in store.db.execute("SELECT * FROM chat_episodes ORDER BY created_at, rowid")]
    old, new = rows
    assert old["active"] == 0 and old["retired_reason"] == "revised"
    assert new["active"] == 1 and new["supersedes_id"] == old["id"] and new["revision"] == 2
    # Recall in a third conversation finds the corrected one only, as data with its date and status.
    found = episodes.recall(store, "我之前的 offer 是哪家面试的", chats.start_new()["id"])
    assert [row["summary"] for row in found] == ["阿里面试收到 offer"]
    assert "用户陈述 · 已发生" in episodes.recall_text(found)
    # Forgetting the conversation the episode came from takes it away.
    chats.forget(second)
    assert episodes.recall(store, "我之前的 offer 是哪家面试的", None) == []


def test_a_new_chat_turn_recalls_episodes_once(tmp_path):
    store, model, io, agent = make_agent(tmp_path, [])
    chats = Conversations(store)
    old = chats.start_new()["id"]
    talk(store, old, ["第一次面试收到 offer，决定不去", "二", "三", "四"])
    episodes.schedule(store, old)
    episodes.process(store, Extractor(lambda data: {"operations": [
        {"op": "add", "summary": "第一次面试收到 offer，决定不去", "event_status": "decided",
         "sources": [{"message_id": data["messages"][0]["id"], "quote": "第一次面试收到 offer"}]}]}))
    agent.new()
    agent.handle("我第一次面试的 offer 后来怎么样了")
    recalled = program(model.seen[-1][1], "过往情景记忆")
    assert len(recalled) == 1 and "决定不去" in recalled[0]["content"]
    agent.handle("第一次面试 offer 再说说")
    assert len(program(model.seen[-1][1], "过往情景记忆")) == 1
