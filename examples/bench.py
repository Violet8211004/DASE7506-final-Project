"""Benchmark 知秋 against the configured real model: fixed public scenarios, a kept database, a report.

Usage: python examples/bench.py OUT_DIR [--only learn,review,chat,plan] [--topics N] [--web]

Settings come only from a temporary config.toml under OUT_DIR (the model and the typed-in prices, as
live_v9_smoke does). Everything runs on public synthetic notes written under OUT_DIR; nothing personal is
read. The database OUT_DIR/state.sqlite is kept, so every number in the report can be traced back:
`zhiqiu --db OUT_DIR/state.sqlite traces --days 1`, `trace TRACE_ID --timeline`, `dashboard`.
  learn   N topics (default all 6): lesson, self-test answered from a script, grading. The lessons run
          offline (local notes only), so no web pages change the cost; --web lets them search as usual;
  review  the first two topics on the day their review falls due: questions and grading again;
  chat    three chat turns: the status tool, reading a note, a web search (when a search is configured);
  plan    one study plan draft from a small note folder, kept as a draft.
The scripted learner answers at once, so durations are the program's and the model's time only.
Writes OUT_DIR/report.md and OUT_DIR/report.json. 2026-10-24 (a Saturday, off-peak) on deepseek-flash:
88 model calls, about 8 minutes, ¥0.72 (one full lesson ¥0.08–0.11); at peak prices expect about twice that
(DeepSeek: weekdays 9–12 and 14–18 Beijing time).
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from zhiqiu import cli, contracts, metrics, pricing  # noqa: E402
from zhiqiu.clock import FixedClock  # noqa: E402
from zhiqiu.flows import QUIZ_PROMPT, run_lesson, run_quiz  # noqa: E402
from zhiqiu.store import Store  # noqa: E402

# (point, file name, note, the learner's answers in order). Answers run out → /end, so grading always happens.
TOPICS = [
    ("TCP 三次握手", "01-TCP三次握手.md",
     "# TCP 三次握手\n## 过程\n客户端发送 SYN（序号 x），服务端回复 SYN+ACK（序号 y，确认号 x+1），客户端再发 ACK"
     "（确认号 y+1），之后连接进入 ESTABLISHED。\n## 为什么是三次\n两次握手时服务端无法确认客户端收到了自己的序号；"
     "已失效的旧 SYN 迟到后会让服务端误建连接、白白占用资源。三次握手让双方都确认对方的收发能力与初始序号。\n"
     "## 相关问题\nSYN 洪泛攻击利用半连接队列：攻击者只发 SYN 不回 ACK，队列被占满。SYN Cookie 不在队列里保存状态，"
     "而是把信息编码进服务端的初始序号，收到 ACK 时再校验。\n",
     ["客户端发 SYN，服务端回 SYN+ACK，客户端再回 ACK，三次之后双方进入已建立状态。",
      "两次的话服务端不知道客户端有没有收到自己的序号，迟到的旧 SYN 还会让服务端白建连接。",
      "SYN 洪泛会占满半连接队列，可以用 SYN Cookie，把状态编码进序号里，不占队列。",
      "确认号是对方序号加一，表示期望收到的下一个字节。"]),
    ("Python GIL", "02-PythonGIL.md",
     "# Python GIL\n## 是什么\nCPython 的全局解释器锁（GIL）保证同一时刻只有一个线程执行 Python 字节码，"
     "它保护了引用计数等解释器内部状态。\n## 影响\nCPU 密集型任务用多线程无法利用多核，因为线程要轮流拿 GIL；"
     "I/O 密集型任务影响小，线程在等待 I/O 时会释放 GIL。\n## 绕开的办法\nCPU 密集型任务用 multiprocessing "
     "多进程，每个进程有自己的解释器和 GIL；或者把热点写成 C 扩展并在计算时释放 GIL；Python 3.13 起提供了实验性的"
     "无 GIL（free-threaded）构建。\n",
     ["GIL 是 CPython 的全局锁，同一时刻只让一个线程执行字节码，主要保护引用计数。",
      "/question 为什么 I/O 密集型的任务受 GIL 影响小？",
      "线程等 I/O 的时候会释放 GIL，所以别的线程能跑。",
      "算数密集的任务用多进程，每个进程自己一个 GIL。"]),
    ("HTTP 缓存", "03-HTTP缓存.md",
     "# HTTP 缓存\n## 强缓存\n响应头 Cache-Control: max-age=秒数（或旧的 Expires）表示在有效期内浏览器直接用本地副本，"
     "不发请求。no-store 表示不缓存，no-cache 表示每次都要先向服务器验证。\n## 协商缓存\n过期后浏览器带上 "
     "If-None-Match（对应 ETag）或 If-Modified-Since（对应 Last-Modified）请求，服务器判断没变就回 304，不带正文；"
     "变了就回 200 和新内容。ETag 比时间更精确。\n## 实践\n带哈希的静态文件名可以设很长的 max-age，HTML 入口用 "
     "no-cache 保证能拿到新版本。\n",
     ["强缓存靠 Cache-Control 的 max-age，有效期内不发请求。",
      "协商缓存带 If-None-Match 去问，没变就 304。",
      "不太清楚。"]),
    ("B+ 树索引", "04-B+树索引.md",
     "# B+ 树索引\n## 结构\nB+ 树是多路平衡树，非叶子节点只存键和子节点指针，所有数据都在叶子节点，叶子之间用链表相连。"
     "\n## 为什么数据库用它\n一个节点对应一个磁盘页，扇出很大，三四层就能放下千万级数据，查询只需几次磁盘 I/O；"
     "叶子链表让范围查询顺着链表扫描即可。\n## InnoDB\n主键索引（聚簇索引）的叶子存整行数据；二级索引的叶子存主键值，"
     "查其他列要回表；覆盖索引包含查询需要的全部列时可以不回表。\n",
     ["所有数据都在叶子节点，非叶子只放键，叶子之间有链表。",
      "扇出大所以树很矮，几次磁盘 I/O 就能查到；范围查询沿着叶子链表扫。",
      "二级索引的叶子存主键，要回表，覆盖索引可以避免回表。"]),
    ("Redis 持久化", "05-Redis持久化.md",
     "# Redis 持久化\n## RDB\nRDB 在某一时刻把内存数据写成快照文件。BGSAVE 时 fork 子进程写盘，借助写时复制，"
     "子进程看到的是 fork 那一刻的数据。恢复快，但两次快照之间的写入可能丢失。\n## AOF\nAOF 把每条写命令追加到文件，"
     "appendfsync 有 always、everysec、no 三档，everysec 最多丢一秒的数据。文件变大后会重写，只保留得到当前状态的最少命令。"
     "\n## 选择\n能接受丢几分钟数据、更看重重启速度时用 RDB；要求少丢数据时用 AOF；也可以两者都开，"
     "Redis 4.0 起支持 RDB+AOF 混合持久化。\n",
     ["RDB 是某一时刻的快照，AOF 记录每条写命令。",
      "我觉得 RDB 是同步写盘的，会阻塞主线程。",
      "要少丢数据选 AOF everysec。"]),
    ("二叉搜索树中序遍历", "06-二叉搜索树中序遍历.md",
     "# 二叉搜索树的中序遍历\n## 顺序\n中序遍历先遍历左子树，再访问根节点，最后遍历右子树；递归在空节点处停止。\n"
     "## 性质\n二叉搜索树中，左子树的键都小于根，右子树的键都大于根，所以中序遍历得到的键是升序的。"
     "可以用这个性质验证一棵树是不是二叉搜索树：中序遍历时检查是否严格递增。\n## 迭代写法\n用栈模拟递归："
     "一路把左孩子压栈，弹出时访问，再转向右子树。\n",
     ["左子树、根、右子树。", "因为左小右大，所以中序出来是升序。", "不会。"]),
]
PLAN_NOTES = {
    "01-进程与线程.md": "# 进程与线程\n## 区别\n进程是资源分配的单位，线程是调度的单位。\n",
    "02-进程状态.md": "# 进程状态\n## 五态模型\n新建、就绪、运行、阻塞、终止。\n",
    "03-调度算法.md": "# 调度算法\n## 常见算法\n先来先服务、短作业优先、时间片轮转、多级反馈队列。\n",
    "04-进程间通信.md": "# 进程间通信\n## 方式\n管道、消息队列、共享内存、信号量、套接字。\n",
}
CHAT_TURNS = [
    "我今天有到期的复习吗？顺便看看我的学习状态。",
    "读一下可读目录里的 03-HTTP缓存.md，用三句话总结强缓存和协商缓存的区别。",
    "帮我联网查一下 Python 3.13 的 free-threaded 构建现在是什么状态，简单说两句就行。",
]
REVIEWS = 2


class BenchIO:
    """A scripted learner: replays inputs (then /end), says yes to sending material, keeps plan drafts.

    `proposals` answers learning or memory proposals in chat; the chat scenario declines them so that a
    turn never turns into an extra lesson."""

    def __init__(self, inputs=(), proposals=True):
        self.inputs, self.proposals, self.said, self.questions = list(inputs), proposals, [], 0

    def ask(self, prompt):
        if prompt == QUIZ_PROMPT:
            self.questions += 1
        return self.inputs.pop(0) if self.inputs else "/end"

    def say(self, text, kind="text", **meta):
        self.said.append(text)

    def confirm(self, text):
        return self.proposals

    def confirm_tool(self, spec, args):
        return True

    def grant_path(self, offer, request_id=None):
        return "deny"

    def plan_card(self, card):
        self.card = {"title": card["title"], "count": card["count"], "basis": card["basis_note"]}
        return "later"


def write_notes(folder: Path, files: dict[str, str]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def timed(step: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    began = time.perf_counter()
    try:
        result = step()
    except Exception as exc:  # one failing scenario is reported, the rest still run
        result = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        print(f"  失败：{result['error']}")
    return {"seconds": round(time.perf_counter() - began, 1), **result}


def learn(db: Path, notes: Path, make_runtime, topics: int, web: bool) -> dict[str, Any]:
    store = Store(db, FixedClock(date.today()))
    service = make_runtime(store)
    done = []
    for point, name, _, answers in TOPICS[:topics]:
        print(f"  学习《{point}》")
        result = timed(lambda: _one_lesson(store, service, point, notes / name, answers, web))
        done.append({"point": point, **result})
    store.close()
    return {"topics": done}


def _one_lesson(store, service, point, path, answers, web):
    io = BenchIO(["/done", *answers])
    result = run_lesson(io, store, service, point, source=path, offline=not web)
    outcome = result.outcome or {}
    return {"result": result.kind, "questions": io.questions, "total": outcome.get("total"),
            "kind": outcome.get("kind")}


def review(db: Path, make_runtime) -> dict[str, Any]:
    first = Store(db)
    tasks = first.db.execute("""SELECT t.kp_id,t.due_date,k.title FROM review_tasks t
        JOIN knowledge_points k ON k.id=t.kp_id WHERE t.state='pending' ORDER BY t.due_date,k.created_at""").fetchall()
    first.close()
    answers = {point: answer for point, _, _, answer in TOPICS}
    done = []
    for task in tasks[:REVIEWS]:
        print(f"  {task['due_date']} 复习《{task['title']}》")
        store = Store(db, FixedClock(date.fromisoformat(task["due_date"])))
        service = make_runtime(store)

        def one():
            ids = [row["id"] for row in store.due_tasks() if row["kp_id"] == task["kp_id"]]
            io = BenchIO(answers.get(task["title"], []))
            result = run_quiz(io, store, service, store.start_attempt(task["kp_id"], "review", ids))
            outcome = result.outcome or {}
            return {"result": result.kind, "questions": io.questions, "total": outcome.get("total")}
        done.append({"point": task["title"], "due": task["due_date"], **timed(one)})
        store.close()
    return {"reviews": done}


def _handle(agent, text: str) -> dict[str, Any]:
    agent.handle(text)
    return {}


def chat(db: Path, notes: Path, make_runtime) -> dict[str, Any]:
    from zhiqiu.agent import ChatAgent
    store = Store(db, FixedClock(date.today()))
    io = BenchIO(proposals=False)
    agent = ChatAgent(store, make_runtime(store), io, read_roots=[notes])
    agent.blocked_dirs = []  # OUT_DIR may sit under %TEMP%, inside AppData
    agent.start()
    turns = []
    for text in CHAT_TURNS:
        print(f"  对话：{text[:24]}…")
        turns.append({"text": text, **timed(lambda: _handle(agent, text))})
    store.close()
    return {"turns": turns}


def plan(db: Path, folder: Path, make_runtime) -> dict[str, Any]:
    from zhiqiu.agent import ChatAgent
    store = Store(db, FixedClock(date.today()))
    io = BenchIO()
    agent = ChatAgent(store, make_runtime(store), io, read_roots=[folder])
    agent.blocked_dirs = []
    agent.start()
    print("  计划草稿《Linux 进程管理》")
    result = timed(lambda: _handle(agent, f"/plan Linux 进程管理 --from {folder}"))
    store.close()
    return {**result, "card": getattr(io, "card", None)}


# ----- the report -----------------------------------------------------------------------------

def _stats(values: list[float]) -> dict[str, Any]:
    values = [value for value in values if value is not None]
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": round(statistics.fmean(values), 4), "median": round(statistics.median(values), 4),
            "min": round(min(values), 4), "max": round(max(values), 4)}


def traces_by_flow(db) -> dict[str, list[dict[str, Any]]]:
    """Every root trace with what it cost: its model calls, tokens, money and duration, grouped by flow."""
    calls = defaultdict(list)
    for row in db.execute("SELECT * FROM llm_calls WHERE trace_id IS NOT NULL"):
        calls[row["trace_id"]].append(row)
    tools = defaultdict(int)
    for row in db.execute("SELECT trace_id FROM tool_calls WHERE trace_id IS NOT NULL"):
        tools[row["trace_id"]] += 1
    flows = defaultdict(list)
    for root in db.execute("""SELECT * FROM spans WHERE parent_span_id IS NULL ORDER BY started_at_ns"""):
        rows = calls[root["trace_id"]]
        flows[f"{root['kind']}:{root['name']}"].append({
            "trace_id": root["trace_id"], "point": root["point"], "status": root["status"],
            "end_reason": root["end_reason"], "seconds": (root["duration_ms"] or 0) / 1000,
            "llm_calls": len(rows), "tool_calls": tools[root["trace_id"]],
            "tokens_in": sum(row["tokens_in"] or 0 for row in rows),
            "tokens_out": sum(row["tokens_out"] or 0 for row in rows),
            "tokens_cached": sum(row["tokens_cached"] or 0 for row in rows), "cost": pricing.calls_cost(rows)})
    return dict(flows)


def first_attempts(db) -> list[dict[str, Any]]:
    return [dict(row) for row in db.execute("""SELECT k.title, a.kind, r.total,
            (SELECT COUNT(*) FROM questions q WHERE q.attempt_id=a.id) AS questions,
            (SELECT COUNT(*) FROM answers n JOIN questions q ON q.id=n.question_id WHERE q.attempt_id=a.id) AS answers
        FROM attempts a JOIN knowledge_points k ON k.id=a.kp_id LEFT JOIN reviews r ON r.attempt_id=a.id
        ORDER BY a.started_at""")]


def collect(db_path: Path, results: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    store = Store(db_path)
    try:
        days = 30  # a database of its own: the window only has to cover the run
        data = {"meta": meta, "scenarios": results, "metrics": metrics.collect(store.db, days),
                "contracts": contracts.check(store.db, days), "failures": contracts.failures(store.db, days),
                "flows": traces_by_flow(store.db), "attempts": first_attempts(store.db)}
    finally:
        store.close()
    data["summary"] = {name: {key: _stats([row[key] for row in rows])
                              for key in ("seconds", "llm_calls", "tool_calls", "tokens_in", "tokens_out", "cost")}
                       for name, rows in data["flows"].items()}
    return data


def _money(value, currency) -> str:
    return "—" if value is None else f"{currency}{value:.4f}"


def _ms(value) -> str:
    return "样本不足" if value is None else f"{value:,} ms"


def render(data: dict[str, Any]) -> str:
    meta, model, cur = data["meta"], data["metrics"]["model"], data["metrics"]["currency"]
    lines = [f"# 知秋基准报告（{meta['started'][:10]}）", "",
             f"- 提交 `{meta['commit']}`，版本 {meta['version']}，模型 `{meta['model']}`，端点 {meta['endpoint']}",
             f"- 开始 {meta['started']}，总耗时 {meta['seconds']} 秒；场景 {', '.join(meta['scenarios'])}；"
             f"讲解{'允许' if meta['web'] else '不'}联网补充资料",
             f"- 数据库 `{meta['db']}`：每个数字都能用 `zhiqiu --db <库> trace TRACE_ID --timeline` 追到具体调用",
             "- 脚本化学习者立即作答，耗时只含程序与模型的时间；价格按每次调用开始时的平峰/高峰价计算", "",
             "## 总览", "",
             "| 指标 | 数值 |", "|---|---|",
             f"| 模型调用 | {model['calls']} 次，错误率 {_pct(model['error_rate'])}，无效输出率 {_pct(model['invalid_rate'])} |",
             f"| 延迟 p50 / p95 | {_ms(model['p50_ms'])} / {_ms(model['p95_ms'])} |",
             f"| 首字 p50 / p95（流式 {model['ttft_samples']} 次） | {_ms(model['ttft_p50_ms'])} / {_ms(model['ttft_p95_ms'])} |",
             f"| Token 输入 / 缓存命中 / 输出 | {model['tokens_in']:,} / {model['tokens_cached']:,}"
             f"（命中率 {_pct(model['cache_hit_rate'])}）/ {model['tokens_out']:,} |",
             f"| 花费 | {_money(model['cost'], cur)} |",
             f"| 运行契约 | {'全部通过' if data['contracts']['passed'] else '有 FAIL'}"
             f"（{_contract_counts(data['contracts'])}） |",
             f"| 失败分类 | {data['failures']['total']} 条 |", ""]
    lines += ["## 按流程（每条 trace 一行汇总）", "",
              "| 流程 | 次数 | 平均耗时 | 最长耗时 | 平均模型调用 | 平均输入 token | 平均输出 token | 平均花费 | 合计花费 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, rows in data["flows"].items():
        stats = data["summary"][name]
        costs = [row["cost"] for row in rows if row["cost"] is not None]
        total = sum(costs) if costs else None
        lines.append(f"| {name} | {len(rows)} | {stats['seconds'].get('mean', 0):.1f} s | {stats['seconds'].get('max', 0):.1f} s"
                     f" | {stats['llm_calls'].get('mean', 0):.1f} | {stats['tokens_in'].get('mean', 0):,.0f}"
                     f" | {stats['tokens_out'].get('mean', 0):,.0f} | {_money(stats['cost'].get('mean'), cur)}"
                     f" | {_money(total, cur)} |")
    lines += ["", "`flow:learn` 一行就是一次完整的“讲解 → 自测 → 评分”。", "",
              "## 按阶段", "",
              "| 阶段 | 调用 | p50 | p95 | 首字 p50 | 输入 token | 输出 token | 无效输出 | 花费 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for stage, row in model["by_stage"].items():
        lines.append(f"| {stage} | {row['calls']} | {_ms(row['p50_ms'])} | {_ms(row['p95_ms'])} | {_ms(row['ttft_p50_ms'])}"
                     f" | {row['tokens_in']:,} | {row['tokens_out']:,} | {row['invalid_output']} | {_money(row['cost'], cur)} |")
    lines += ["", "## 每次学习与复习", "", "| 流程 | 知识点 | 耗时 | 模型调用 | 输入 token | 输出 token | 花费 | trace |",
              "|---|---|---|---|---|---|---|---|"]
    for name in ("flow:learn", "flow:review"):
        for row in data["flows"].get(name, []):
            lines.append(f"| {name} | {row['point']} | {row['seconds']:.1f} s | {row['llm_calls']} | {row['tokens_in']:,}"
                         f" | {row['tokens_out']:,} | {_money(row['cost'], cur)} | `{row['trace_id']}` |")
    lines += ["", "## 自测与复习", "", "| 知识点 | 类型 | 题数 | 作答 | 总分 |", "|---|---|---|---|---|"]
    for row in data["attempts"]:
        lines.append(f"| {row['title']} | {'复习' if row['kind'] == 'review' else '首次自测'} | {row['questions']}"
                     f" | {row['answers']} | {'—' if row['total'] is None else row['total']} |")
    tools, loops = data["metrics"]["tools"], data["metrics"]["loops"]
    lines += ["", "## 工具、循环与护栏", "",
              f"- 工具调用 {tools['calls']} 次，按状态 {json.dumps(tools['by_status'], ensure_ascii=False)}，"
              f"重试率 {_pct(tools['retry_rate'])}",
              f"- 按工具：{json.dumps({k: v['calls'] for k, v in tools['by_tool'].items()}, ensure_ascii=False)}",
              f"- 工具循环 {loops['count']} 次，结束原因 {json.dumps(loops['end_reasons'], ensure_ascii=False)}",
              f"- 护栏触发 {json.dumps(data['metrics']['guardrails'], ensure_ascii=False) or '{}'}", "",
              "## 运行契约", ""]
    marks = {"pass": "PASS", "fail": "FAIL", "insufficient": "证据不足"}
    lines += [f"- {marks.get(item['status'], item['status'])} `{item['check']}`：检查 {item['checked']} 项"
              + (f"，失败 {item['failures']}" if item["failures"] else "") for item in data["contracts"]["results"]]
    lines += ["", "## 失败分类", ""]
    lines += [f"- {item['category']}：{item['count']} 条" for item in data["failures"]["categories"]] or ["- 无"]
    errors = [(name, row) for name, rows in _scenario_rows(data["scenarios"]) for row in rows if row.get("error")]
    if errors:
        lines += ["", "## 场景出错", ""] + [f"- {name}《{row.get('point', row.get('text', ''))}》：{row['error']}"
                                          for name, row in errors]
    return "\n".join(lines) + "\n"


def _scenario_rows(scenarios):
    for name, value in scenarios.items():
        rows = value.get("topics") or value.get("reviews") or value.get("turns") or [value]
        yield name, rows


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _contract_counts(data) -> str:
    counts = defaultdict(int)
    for item in data["results"]:
        counts[item["status"]] += 1
    return f"PASS {counts['pass']}，证据不足 {counts['insufficient']}，FAIL {counts['fail']}"


def git_commit() -> str:
    root = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=root, capture_output=True,
                               text=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "?"


def run(out: Path, only: set[str], topics: int, web: bool, make_runtime=None) -> dict[str, Any]:
    """Run the scenarios into OUT_DIR/state.sqlite and write the report. `make_runtime(store)` builds the
    learning runtime; by default the real one from the settings (tests pass scripted models)."""
    from zhiqiu import __version__
    make_runtime = make_runtime or cli.runtime
    db = out / "state.sqlite"
    if db.exists():
        raise SystemExit(f"{db} 已存在：基准每次用一个新目录，免得混进上一次的数据")
    notes = write_notes(out / "notes", {name: text for _, name, text, _ in TOPICS})
    started, began = datetime.now().astimezone(), time.perf_counter()
    results = {}
    steps = (("learn", lambda: learn(db, notes, make_runtime, topics, web)), ("review", lambda: review(db, make_runtime)),
             ("chat", lambda: chat(db, notes, make_runtime)),
             ("plan", lambda: plan(db, write_notes(out / "plan-notes", PLAN_NOTES), make_runtime)))
    for name, step in steps:
        if name in only:
            print(f"[{name}]")
            results[name] = timed(step)
    meta = {"commit": git_commit(), "version": __version__, "model": os.environ.get("ZHIQIU_LLM_MODEL", "?"),
            "endpoint": os.environ.get("ZHIQIU_LLM_BASE_URL", "?"), "started": started.isoformat(timespec="seconds"),
            "seconds": round(time.perf_counter() - began, 1), "scenarios": [n for n, _ in steps if n in only],
            "web": web, "topics": topics, "db": str(db)}
    data = collect(db, results, meta)
    (out / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text(render(data), encoding="utf-8")
    return data


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else {
        "learn", "review", "chat", "plan"}
    topics = int(sys.argv[sys.argv.index("--topics") + 1]) if "--topics" in sys.argv else len(TOPICS)
    from live_v9_smoke import isolated_config
    print(f"配置只来自 {isolated_config(out)}")
    data = run(out, only, topics, "--web" in sys.argv)
    model = data["metrics"]["model"]
    print(f"模型调用 {model['calls']} 次，花费 {_money(model['cost'], data['metrics']['currency'])}；"
          f"契约{'全部通过' if data['contracts']['passed'] else '有 FAIL'}；报告 {out / 'report.md'}")
    return 0 if data["contracts"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
