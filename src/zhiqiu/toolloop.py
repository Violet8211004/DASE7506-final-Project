"""Bounded tool loop for the few program steps that allow one (restricted ReAct).

The program opens the loop, fixes which tools it may use and how many rounds it may
take, and decides afterwards what to do with the result. Saving, grading and
scheduling never happen here.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Protocol

from . import guardrails, tracing
from .context import ContextManager, ModelRequest
from .materials import Material
from .model import accepts
from .tools import ToolError, ToolExecutor, ToolRegistry, ToolScope, ToolSpec

MAX_ROUNDS = 5
# Wall-clock budget for one whole loop. Rounds alone do not bound time: each model call
# may take up to its own timeout, plus every tool call in that round.
LOOP_SECONDS = 180.0
MODEL_CALL_SECONDS = 60.0
# The closing answer after the loop stops gets a short timeout of its own.
GRACE_SECONDS = 30.0
LEAK_RUN_CHARS = 15
# A copied run must also hold this many words: one long English term ("multiprocessing" is 15 letters)
# or an identifier is not copied prose, while 15 Chinese characters or a few English words are.
LEAK_MIN_WORDS = 3
QUERY_MAX_CHARS = 200
_URL = re.compile(r"https?://\S+")
# A word: a run of Latin letters, digits or underscores, or any one other non-ASCII character (a Chinese
# character, full-width punctuation).
_WORD = re.compile(r"[A-Za-z0-9_]+|[^\x00-\x7f\s]")
STOP_REASONS = {"done": "模型结束", "max_rounds": "达到轮数上限", "budget": "上下文预算即将用完",
                "deadline": "超过循环总时限", "proposal": "模型提出了建议，等待用户确认"}


class Draft:
    """The text of the round being received, shown to the user as it streams in.

    A round may still end in tool calls, and then its text is not the answer (7.2 never showed it):
    the draft is withdrawn and the next round starts a new one. The answer that is finally said
    carries `stream_id`, so the page replaces the draft with it."""

    def __init__(self, io: Any):
        self.io = io
        self.stream_id = uuid.uuid4().hex
        self.shown = False

    def piece(self, text: str) -> None:
        self.shown = True
        self.io.stream(self.stream_id, text)

    def withdraw(self) -> None:
        if self.shown:
            self.io.stream_reset(self.stream_id)
        self.stream_id = uuid.uuid4().hex
        self.shown = False


@dataclass(frozen=True)
class LoopResult:
    status: str
    rounds: int
    loop_id: str
    materials: tuple[Material, ...]
    final: dict[str, Any]
    # The last answer's raw text, for steps that want prose rather than JSON.
    text: str = ""
    # With stop_on: the name and value of the call that ended the loop.
    stopped_by: tuple[str, Any] | None = None
    # With steering: adjustments a model call saw, and those added that no model call got to see.
    steered: tuple[Any, ...] = ()
    unapplied: tuple[Any, ...] = ()

    @property
    def reason(self) -> str:
        return STOP_REASONS[self.status]


class Steering(Protocol):
    """What a loop asks at the end of each round about adjustments to the task it runs (see steering.py)."""

    def take(self, final: bool) -> list[Any]:
        """Adjustments received so far, oldest first; final=True also stops accepting when there are none."""

    def message(self, item: Any) -> dict[str, Any]:
        """The adjustment as a message for the model."""

    def applied(self, items: list[Any], round_number: int, after_answer: bool) -> None:
        """A model call has now seen these (after_answer: an answer it had given was set aside for them)."""


def query_leak_check(private: Iterable[Material], point: str = "", run: int = LEAK_RUN_CHARS,
                     max_chars: int = QUERY_MAX_CHARS) -> Callable[[ToolSpec, dict[str, Any]], None]:
    """Reject a query that is too long or copies a run of private material text: `run` characters
    that also make up LEAK_MIN_WORDS words, so a single long term shared with the notes is no leak.

    The knowledge point is the user's own input, so its text never counts as a leak.
    """
    # Links in notes are public references, and different pages of one site share long URL
    # fragments; only the surrounding prose counts as private text.
    texts = [_URL.sub("\x00", item.content) for item in private]

    def check(spec: ToolSpec, args: dict[str, Any]) -> None:
        query = args.get("query")
        if isinstance(query, str) and len(query) > max_chars:
            raise ToolError("invalid_args", f"查询超过 {max_chars} 字符", rule="leak_check")
        # Every outgoing string counts: a URL can carry copied text as well as a query can.
        for value in args.values():
            if not isinstance(value, str):
                continue
            checked = value.replace(point, "\x00") if point else value
            for start in range(len(checked) - run + 1):
                fragment = checked[start:start + run]
                if ("\x00" not in fragment and any(fragment in text for text in texts)
                        and len(_WORD.findall(fragment)) >= LEAK_MIN_WORDS):
                    raise ToolError("invalid_args", f"参数包含本地资料原文（连续 {run} 字以上），请只写知识点和缺口",
                                    rule="leak_check")
    return check


def _tool_message(call_id: str, value: Any) -> dict[str, Any]:
    if isinstance(value, ToolError):
        payload: Any = {"error": value.kind, "message": str(value)}
    elif isinstance(value, list) and all(isinstance(item, Material) for item in value):
        payload = {"results": [{"source": item.source, "content": item.content} for item in value]}
    else:
        payload = {"result": value}
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(payload, ensure_ascii=False, default=str)}


def _parse_final(message: dict[str, Any]) -> dict[str, Any]:
    content = (message.get("content") or "").strip()
    if content.startswith("```"):
        content = content.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


class ToolLoop:
    def __init__(self, model: Any, context: ContextManager, registry: ToolRegistry, executor: ToolExecutor,
                 max_rounds: int = MAX_ROUNDS, deadline_s: float = LOOP_SECONDS,
                 clock: Callable[[], float] = time.monotonic):
        self.model = model
        self.context = context
        self.registry = registry
        self.executor = executor
        self.max_rounds = max_rounds
        self.deadline_s = deadline_s
        self.clock = clock

    def _observe(self, request: ModelRequest, sent: list[dict[str, Any]]) -> None:
        """Keep the provider's prompt token count for exactly what was sent, as _invoke does."""
        if getattr(self.model, "last_usage_request_build_id", None) == request.build_id:
            self.context.observe_messages(sent, (getattr(self.model, "last_usage", None) or {}).get("prompt_tokens"))

    def run(self, request: ModelRequest, tool_names: list[str], scope: ToolScope,
            require_final: bool = False, final_instruction: str | None = None,
            stop_on: frozenset[str] = frozenset(), draft: Draft | None = None,
            steering: Steering | None = None,
            on_tool: Callable[[dict[str, Any]], None] | None = None,
            loop_id: str | None = None) -> LoopResult:
        """require_final: when the rounds or the time run out, ask once more for the answer with tools off.

        stop_on: a successful call to one of these tools ends the loop at once (status "proposal");
        later calls of that round only get a "not run" reply. The deadline is checked before every
        round and every tool call, and no model call may wait longer than the time left, so one
        loop overruns its deadline by at most one tool call.

        steering: looked at once per round, where the round ends: after the whole batch of tool calls (never
        between two of them), and before an answer without tools ends the loop. Adjustments found there follow
        the round's tool results and the loop goes on within the same rounds and deadline; none is taken when no
        round is left to act on it. A stop for a proposal stays a stop.

        on_tool: called once per tool call with what it did (see _fact), for the conversation's records.
        """
        store = getattr(self.context, "store", None)
        loop_id = loop_id or str(uuid.uuid4())
        if store is None:
            return self._run(request, tool_names, scope, require_final, final_instruction, stop_on, loop_id,
                             draft, steering, on_tool)
        with tracing.span(store, "loop", request.stage or "tool_loop") as span:
            span.set(loop_id=loop_id, max_rounds=self.max_rounds)
            result = self._run(request, tool_names, scope, require_final, final_instruction, stop_on, loop_id, draft,
                               steering, on_tool)
            span.set(end_reason=result.status, rounds=result.rounds,
                     **({"steered": len(result.steered)} if result.steered else {}),
                     **({"steer_unapplied": len(result.unapplied)} if result.unapplied else {}))
            if result.status in ("max_rounds", "deadline", "budget"):
                guardrails.record(store, "loop_limit", "stopped", result.reason, stage=request.stage,
                                  end_reason=result.status, kp_id=request.kp_id, attempt_id=request.attempt_id)
            return result

    def _run(self, request: ModelRequest, tool_names: list[str], scope: ToolScope, require_final: bool,
             final_instruction: str | None, stop_on: frozenset[str], loop_id: str,
             draft: Draft | None = None, steering: Steering | None = None,
             on_tool: Callable[[dict[str, Any]], None] | None = None) -> LoopResult:
        deadline = self.clock() + self.deadline_s
        # A model that cannot stream (scripted ones in tests) is called exactly as before.
        listen = ({"on_delta": draft.piece} if draft is not None and accepts(self.model.tool_round, "on_delta")
                  else {})
        tools = self.registry.openai_schema(tool_names)
        messages: list[dict[str, Any]] = [dict(message) for message in request.messages]
        materials: dict[tuple[str, str], Material] = {}
        status, final, rounds, text = "max_rounds", {}, 0, ""
        stopped_by: tuple[str, Any] | None = None
        # Adjustments added to the messages that no model call has seen yet, and those one has.
        delivered: list[Any] = []
        after_answer = False
        steered: list[Any] = []
        for round_number in range(1, self.max_rounds + 1):
            estimate, limit = self.context.estimate(messages)
            if limit is not None and estimate > limit:
                status = "budget"
                break
            left = deadline - self.clock()
            if left <= 0:
                status = "deadline"
                break
            rounds = round_number
            tracing.progress(round=round_number, max_rounds=self.max_rounds, tool=None)
            sent = list(messages)
            message = self.model.tool_round(request, messages, tools, timeout_s=min(MODEL_CALL_SECONDS, left), **listen)
            self._observe(request, sent)
            if delivered and steering is not None:
                steering.applied(delivered, round_number, after_answer)
                steered += delivered
                delivered, after_answer = [], False
            calls = message.get("tool_calls") or []
            if calls and draft is not None:
                draft.withdraw()
            if not calls:
                # An answer without tools also ends a round: adjustments are looked for here too, only with a round
                # left to act on them, and the last look closes the run to new ones.
                items = (steering.take(final=True) if steering is not None and self._room(round_number, deadline)
                         else [])
                if items:
                    if draft is not None:
                        draft.withdraw()
                    content = (message.get("content") or "").strip()
                    if content:
                        messages.append({"role": "assistant", "content": content})
                    messages.extend(steering.message(item) for item in items)
                    delivered, after_answer = list(items), True
                    continue
                status, final, text = "done", _parse_final(message), (message.get("content") or "").strip()
                break
            messages.append({key: value for key, value in message.items() if value is not None})
            round_scope = replace(scope, loop_id=loop_id, round=round_number, names=frozenset(tool_names))
            for call in calls:
                call_id = str(call.get("id") or uuid.uuid4())
                function = call.get("function") or {}
                name = function.get("name")
                try:
                    args = json.loads(function.get("arguments") or "{}")
                except (TypeError, json.JSONDecodeError):
                    args = function.get("arguments")
                started, ran, audit_id = False, False, None
                try:
                    if stopped_by is not None:
                        raise ToolError("denied", "已有待用户确认的建议，本次调用未执行")
                    if self.clock() >= deadline:
                        # Every call still needs a tool message, but none may start after the deadline.
                        status = "deadline"
                        raise ToolError("timeout", "已超过工具循环总时限，本次调用未执行")
                    tracing.progress(tool=str(name))
                    started = True
                    result = self.executor.run(str(name), args, round_scope)
                    value, audit_id, ran = result.value, result.call_id, True
                    if name in stop_on:
                        stopped_by = (str(name), value)
                except ToolError as exc:
                    value = exc
                    if started:
                        ran, audit_id = exc.ran, exc.audit_id
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, Material):
                            materials.setdefault((item.source, item.content_hash), item)
                reply = _tool_message(call_id, value)
                messages.append(reply)
                if on_tool is not None:
                    on_tool(_fact(self.registry.get(str(name)), loop_id, round_number, call_id, audit_id, str(name),
                                  args, value, started, ran, reply["content"]))
            if stopped_by is not None:
                status = "proposal"
                break
            if status == "deadline":
                break
            # The whole batch has its results; now, and only now, adjustments join the conversation.
            if steering is not None and self._room(round_number, deadline):
                items = steering.take(final=False)
                if items:
                    messages.extend(steering.message(item) for item in items)
                    delivered = list(items)
        if require_final and status in ("max_rounds", "deadline"):
            used_up = "工具轮数已用完" if status == "max_rounds" else "工具循环已超过总时限"
            closing = final_instruction or "不要再调用工具，直接按本阶段要求返回最终 JSON。"
            messages.append({"role": "user", "content": f"{used_up}。{closing}"})
            estimate, limit = self.context.estimate(messages)
            if limit is None or estimate <= limit:
                tracing.progress(tool=None, closing=True)
                closing_message = self.model.tool_round(request, messages, tools, tool_choice="none",
                                                        timeout_s=GRACE_SECONDS, **listen)
                final, text = _parse_final(closing_message), (closing_message.get("content") or "").strip()
        return LoopResult(status, rounds, loop_id, tuple(materials.values()), final, text, stopped_by,
                          tuple(steered), tuple(delivered))

    def _room(self, round_number: int, deadline: float) -> bool:
        """Whether one more round could still run: only then is an adjustment worth taking."""
        return round_number < self.max_rounds and self.clock() < deadline


# Tools whose body can be read again from where it came: the record keeps the reference, not the text.
REF_ARGS = {"read_file": "path", "fetch_url": "url", "write_file": "path", "notion_page": "page"}
# What a record keeps of any other result, and of each string argument.
FACT_RESULT_CHARS = 1500
FACT_ARGS_CHARS = 300
# Permissions whose calls change something outside the conversation: a failure after such a call started may
# have done it anyway.
SIDE_EFFECTS = frozenset({"write_file", "external_mcp"})


def _fact(spec: ToolSpec | None, loop_id: str, round_number: int, call_id: str, audit_id: str | None, name: str,
          args: Any, value: Any, started: bool, ran: bool, reply: str) -> dict[str, Any]:
    """One tool call's facts for the conversation's records. Planned is not done: a call refused before it ran
    is "not_run" or refused, and a failure after a side-effecting handler started is "unknown", not "error"."""
    if isinstance(value, ToolError):
        side_effect = spec is not None and spec.permission in SIDE_EFFECTS
        if not started:
            status = "not_run"
        elif ran and side_effect and value.kind in ("internal", "timeout", "network", "upstream"):
            status = "unknown"
        else:
            status = value.kind if value.kind in ("invalid_args", "denied", "timeout") else "error"
        error_kind: str | None = value.kind
    else:
        status, error_kind = "ok", None
    ref_key = REF_ARGS.get(name)
    ref = str(args.get(ref_key)) if ref_key and isinstance(args, dict) and args.get(ref_key) else None
    shown: dict[str, Any] = {}
    for key, item in (args.items() if isinstance(args, dict) else []):
        if key == "content" and isinstance(item, str):
            shown[key] = f"（{len(item)} 字，不保存）"
        elif isinstance(item, str) and len(item) > FACT_ARGS_CHARS:
            shown[key] = item[:FACT_ARGS_CHARS] + f"…（共 {len(item)} 字）"
        else:
            shown[key] = item
    # A re-readable body is referenced, not copied; any other result keeps a capped excerpt.
    body = "" if ref and status == "ok" else reply[:FACT_RESULT_CHARS]
    return {"loop_id": loop_id, "round": round_number, "tool_call_id": call_id, "audit_id": audit_id,
            "tool": name, "args": shown, "status": status, "error_kind": error_kind,
            "result_text": body, "result_chars": len(reply), "truncated": len(body) < len(reply),
            "result_hash": hashlib.sha256(reply.encode("utf-8")).hexdigest(), "result_ref": ref}
