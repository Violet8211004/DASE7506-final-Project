"""Steering: what the user sends while a chat turn runs (27).

Two kinds of input reach a busy workbench. "queue" waits for the running turn to end and then runs as a turn
of its own. "steer" adjusts the running turn: it is kept until the tool loop reaches the end of a round (after
the whole batch of tool calls, or after an answer without tools), then added to the loop's messages, and the
loop goes on within the same rounds and deadline. Nothing interrupts a tool that is running, and calls already
made keep their results.

The box is shared by the HTTP threads (add) and the worker thread (take, close). Its lock decides the race
between an adjustment arriving and the run ending: once the loop has looked one last time and found nothing,
the run stops accepting, and a later adjustment is refused at once instead of being accepted and lost.
Every input is recorded in chat_inputs through the box's own connection, so a reloaded page can still see
what was received, applied or refused; "applied" is written by the worker in the transaction that saves the
adjustment as a conversation message.
"""
from __future__ import annotations

import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .redact import redact

MODES = ("steer", "queue")
# Inputs waiting at once: a run that takes this many adjustments, or a queue this long, is refused more.
MAX_PENDING = 5
MAX_QUEUED = 5
# A client's id for an input, so a retried POST is the same input: letters, digits, - and _.
_INSTRUCTION_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
# Why an adjustment was not applied, as the page and the turn's closing note say it.
REASONS = {"finished": "任务已经结束", "closing": "任务正在结束，来不及应用", "max_rounds": "工具轮数已用完",
           "deadline": "已超过循环总时限", "budget": "上下文预算即将用完", "proposal": "任务停在待你确认的建议上",
           "error": "本轮出错", "cancelled": "本轮已取消", "restart": "工作台重启前没有应用",
           "no_run": "没有正在运行的任务", "too_many": f"同一任务最多 {MAX_PENDING} 条待应用的调整",
           "queue_full": f"最多排队 {MAX_QUEUED} 条", "stopped": "工作台已关闭"}


class SteerRejected(ValueError):
    """An input the box refused; `reason` is one of REASONS."""

    def __init__(self, reason: str, instruction_id: str | None = None):
        super().__init__(REASONS.get(reason, reason))
        self.reason = reason
        self.instruction_id = instruction_id


@dataclass(frozen=True)
class SteerItem:
    id: str
    run_id: str
    seq: int
    text: str


def instruction_id(value: Any) -> str:
    """A client's id, checked; a new one when none was given."""
    if value in (None, ""):
        return uuid.uuid4().hex
    if not isinstance(value, str) or not _INSTRUCTION_ID.match(value):
        raise ValueError("instruction_id 只能是 8 到 64 个字母、数字、- 或 _")
    return value


class SteerBox:
    def __init__(self, db_path: Path, now: Callable[[], str] | None = None,
                 emit: Callable[..., Any] | None = None):
        self.db_path = Path(db_path)
        self._now = now or (lambda: datetime.now().astimezone().isoformat(timespec="seconds"))
        self.emit = emit
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        # The running turn's run, while it may still take adjustments.
        self._run: dict[str, Any] | None = None
        self._pending: list[SteerItem] = []
        self._queued = 0

    # ----- the box's own connection (only used under the lock) -------------------------------------

    def _conn(self) -> sqlite3.Connection:
        if self._db is None:
            self._db = sqlite3.connect(self.db_path, isolation_level=None, timeout=10, check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA busy_timeout=10000")
        return self._db

    def close(self) -> None:
        with self._lock:
            if self._run is not None:
                self._run["accepting"] = False
            if self._db is not None:
                self._db.close()
                self._db = None

    def _insert(self, item_id: str, conversation_id: str, run_id: str | None, mode: str, seq: int, text: str,
                status: str, reason: str = "") -> None:
        db = self._conn()
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute("""INSERT INTO chat_inputs(id,conversation_id,target_run_id,mode,seq,content,status,reason,created_at)
                VALUES(?,?,?,?,?,?,?,?,?)""", (item_id, conversation_id, run_id, mode, seq, redact(text), status,
                                               reason, self._now()))
        except BaseException:
            db.rollback()
            raise
        db.commit()

    def _existing(self, item_id: str) -> dict[str, Any] | None:
        row = self._conn().execute("SELECT * FROM chat_inputs WHERE id=?", (item_id,)).fetchone()
        return dict(row) if row else None

    def _set(self, ids: list[str], status: str, reason: str) -> None:
        if not ids:
            return
        db = self._conn()
        db.execute("BEGIN IMMEDIATE")
        try:
            db.executemany("UPDATE chat_inputs SET status=?,reason=? WHERE id=? AND status IN ('pending','queued')",
                           [(status, reason, item) for item in ids])
        except BaseException:
            db.rollback()
            raise
        db.commit()

    # ----- the worker: one run per chat turn -------------------------------------------------------

    def begin(self, run_id: str, conversation_id: str) -> None:
        """A chat turn started (its chat_runs row is the worker's to write); adjustments may target it."""
        with self._lock:
            self._run = {"id": run_id, "conversation_id": conversation_id, "accepting": True, "seq": 0}
            self._pending = []
        if self.emit:
            self.emit("run", run_id=run_id, state="running")

    @property
    def run_id(self) -> str | None:
        """The run adjustments go to now; None between turns or once the run stopped accepting."""
        with self._lock:
            return self._run["id"] if self._run and self._run["accepting"] else None

    def take(self, run_id: str, final: bool = False) -> list[SteerItem]:
        """The adjustments received so far for this run, in order. final: the loop is about to end; when there
        is none, the run stops accepting in the same step, so nothing can arrive in between and be lost."""
        with self._lock:
            if not self._run or self._run["id"] != run_id:
                return []
            items, self._pending = self._pending, []
            if final and not items:
                self._run["accepting"] = False
            return items

    def finish(self, run_id: str, reason: str, unapplied: list[SteerItem] = ()) -> list[SteerItem]:
        """The run ended: refuse what it did not apply (still waiting, or added to messages no model call saw)."""
        with self._lock:
            if not self._run or self._run["id"] != run_id:
                left: list[SteerItem] = []
            else:
                left, self._pending = self._pending, []
                self._run = None
            refused = list(unapplied) + left
            self._set([item.id for item in refused], "rejected", reason)
        for item in refused:
            self._emit_item(item, "rejected", reason)
        if self.emit:
            self.emit("run", run_id=run_id, state="finished")
        return refused

    def _emit_item(self, item: SteerItem, status: str, reason: str = "", **extra: Any) -> None:
        if self.emit:
            self.emit("steer", instruction_id=item.id, run_id=item.run_id, status=status, text=item.text,
                      reason=reason, reason_text=REASONS.get(reason, reason), **extra)

    def applied(self, item: SteerItem, round_number: int) -> None:
        """Said to the page once the worker saved it as applied."""
        self._emit_item(item, "applied", applied_round=round_number)

    # ----- the HTTP threads ------------------------------------------------------------------------

    def add(self, text: str, run_id: str | None, conversation_id: str, item_id: str) -> dict[str, Any]:
        """An adjustment for the running turn. A retried id answers with what happened to the first; a run that
        ended, or is ending, refuses it (recorded as rejected, never accepted and dropped)."""
        with self._lock:
            existing = self._existing(item_id)
            if existing is not None:
                return {"instruction_id": item_id, "status": existing["status"], "reason": existing["reason"],
                        "duplicate": True}
            run = self._run
            reason = ("no_run" if run is None or run["id"] != run_id else
                      "closing" if not run["accepting"] else
                      "too_many" if len(self._pending) >= MAX_PENDING else "")
            if reason:
                if run_id and conversation_id:
                    # A refusal is recorded too, against the conversation, so it is not silently gone; failing to
                    # record it must not turn the refusal into a server error.
                    try:
                        self._insert(item_id, conversation_id, None, "steer", 0, text, "rejected", reason)
                    except sqlite3.Error:
                        pass
                raise SteerRejected(reason, item_id)
            run["seq"] += 1
            item = SteerItem(item_id, run["id"], run["seq"], text)
            self._insert(item_id, run["conversation_id"], run["id"], "steer", item.seq, text, "pending")
            self._pending.append(item)
        self._emit_item(item, "pending")
        return {"instruction_id": item_id, "status": "pending", "seq": item.seq}

    def queue(self, text: str, conversation_id: str, item_id: str) -> dict[str, Any]:
        """A message for after the running turn: recorded as queued; the worker marks it started."""
        with self._lock:
            existing = self._existing(item_id)
            if existing is not None:
                return {"instruction_id": item_id, "status": existing["status"], "duplicate": True}
            if self._queued >= MAX_QUEUED:
                raise SteerRejected("queue_full", item_id)
            self._queued += 1
            self._insert(item_id, conversation_id, None, "queue", 0, text, "queued")
        return {"instruction_id": item_id, "status": "queued"}

    def started(self, item_id: str) -> None:
        """The worker took a queued message; it is a turn of its own from now on."""
        with self._lock:
            self._queued = max(0, self._queued - 1)
            self._conn().execute("UPDATE chat_inputs SET status='started' WHERE id=? AND status='queued'", (item_id,))

    def dropped(self, item_ids: list[str], reason: str) -> None:
        with self._lock:
            self._queued = max(0, self._queued - len(item_ids))
            self._set(list(item_ids), "rejected", reason)

    def recover(self) -> int:
        """At start-up: runs a previous process left running were interrupted, and what they had not applied (or
        a queue it never got to) is refused; nothing is replayed. Returns how many inputs were refused."""
        with self._lock:
            db = self._conn()
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("""UPDATE chat_runs SET status='interrupted',accepting=0,end_reason='restart',finished_at=?
                    WHERE status='running'""", (self._now(),))
                count = db.execute("""UPDATE chat_inputs SET status='rejected',reason='restart'
                    WHERE status IN ('pending','queued')""").rowcount
            except BaseException:
                db.rollback()
                raise
            db.commit()
            return count


def steer_text(text: str, seq: int) -> str:
    """An adjustment as the model reads it in the running loop."""
    return (f"【任务进行中用户发来的调整（第 {seq} 条，由程序在本轮结束处转交）】\n{text}\n"
            "按这条调整继续当前任务：已经执行的操作及其结果保持不变，不要重做已完成的工具调用。")
