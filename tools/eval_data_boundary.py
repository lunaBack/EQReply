# -*- coding: utf-8 -*-
"""Reproducible, 100% offline evaluation benchmark for ``core.data_boundary``.

    python -m tools.eval_data_boundary [--repeat 20] [--json-out path] [--md-out path]

What this measures
------------------
Two paths per task:

* ``local`` — the real, measured local small-model / heuristic helpers that ship in
  ``core.data_boundary`` (``local_classify_intent``, ``redact_text`` / ``redact_payload``,
  ``local_retrieve_messages``, ``local_summarize_messages``, ``local_proofread_messages``,
  ``local_draft_replies``).  Latency and ``tracemalloc`` peak are **real measurements**.
* ``hybrid_simulated`` — a **simulated** in-process stand-in for the hybrid cloud path.
  It performs the real outbound pipeline (redaction + outbound manifest recording) and then
  answers from canned, in-file data.  There are **no live API calls, no network egress and no
  cost**; its latency is *modelled* (measured in-process stub time + documented simulated
  network RTT / inference constants) and is labelled as simulated everywhere in the report.

Zero network guarantee
----------------------
``socket.socket.connect`` / ``connect_ex`` are replaced by a guard that raises
``AssertionError("network egress forbidden in offline eval")`` for the whole run, so any
accidental egress fails loudly instead of silently reaching a provider.

Everything else is fictional: fictional conversations, fictional secrets, and
``tempfile.TemporaryDirectory`` for the retrieval store.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Callable

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import data_boundary  # noqa: E402  (needs _ROOT on sys.path)

__all__ = ["run_evaluation", "format_markdown", "main"]

# ---------------------------------------------------------------------------
# Simulated (NOT real) hybrid latency model — documented constants, no sleeping.
# ---------------------------------------------------------------------------

SIMULATED = True
SIMULATED_NOTE = (
    "simulated in-process baseline: no live API calls, no network egress, no cost; "
    "latency = measured stub time + modelled network RTT + modelled inference time"
)
SIMULATED_NETWORK_RTT_MS = 180.0
SIMULATED_INFERENCE_MS = {
    "intent": 420.0,
    "redaction": 35.0,
    "retrieval": 260.0,
    "summarization": 900.0,
    "proofreading": 700.0,
    "drafting": 1100.0,
}
SIMULATED_ENDPOINT = "https://simulated-cloud.invalid/v1?token=simulated&user=simulated"
SIMULATED_PROVIDER = "simulated-cloud"
SIMULATED_MODEL = "simulated-model"

_GUARD_MESSAGE = "network egress forbidden in offline eval"


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------


class _OfflineEgressGuard:
    """Replace ``socket.socket.connect`` / ``connect_ex`` with a hard failure."""

    def __init__(self) -> None:
        self._connect = None
        self._connect_ex = None

    def __enter__(self) -> "_OfflineEgressGuard":
        self._connect = socket.socket.connect
        self._connect_ex = socket.socket.connect_ex

        def _blocked(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(_GUARD_MESSAGE)

        socket.socket.connect = _blocked  # type: ignore[assignment]
        socket.socket.connect_ex = _blocked  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: Any) -> bool:
        socket.socket.connect = self._connect  # type: ignore[assignment]
        socket.socket.connect_ex = self._connect_ex  # type: ignore[assignment]
        return False


# ---------------------------------------------------------------------------
# Timing / memory helpers
# ---------------------------------------------------------------------------


# When False, ``_bench`` must not open its own tracemalloc window because an outer
# window (the total-process measurement in ``run_evaluation``) already owns it.
_STATE = {"inner_tracemalloc": True}


def _pct(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    low = int(k)
    high = min(low + 1, len(ordered) - 1)
    frac = k - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def _bench(call: Callable[[], dict], repeat: int) -> tuple[dict, list[float], float]:
    """Run ``call`` ``repeat`` times for latency, then again under tracemalloc for peak KB."""
    n = max(1, int(repeat))
    samples: list[float] = []
    metrics: dict = {}
    for _ in range(n):
        start = time.perf_counter()
        metrics = call()
        samples.append((time.perf_counter() - start) * 1000.0)

    if not _STATE["inner_tracemalloc"]:
        # An outer window owns tracemalloc right now (total-process measurement).
        for _ in range(n):
            call()
        return metrics, samples, 0.0

    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.stop()
    tracemalloc.start()
    try:
        for _ in range(n):
            call()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        if was_tracing:
            tracemalloc.start()
    return metrics, samples, peak / 1024.0


def _timing(samples: list[float], peak_kb: float, extra_ms: float = 0.0) -> dict:
    adjusted = [value + extra_ms for value in samples]
    return {
        "p50_ms": round(_pct(adjusted, 50.0), 3),
        "p95_ms": round(_pct(adjusted, 95.0), 3),
        "peak_kb": round(float(peak_kb), 2),
    }


def _modelled_ms(task: str) -> float:
    return SIMULATED_NETWORK_RTT_MS + SIMULATED_INFERENCE_MS.get(task, 0.0)


def _manifest_count() -> int:
    return len(data_boundary.recent_manifests(1000))


# ---------------------------------------------------------------------------
# Simulated hybrid client
# ---------------------------------------------------------------------------


class SimulatedHybridClient:
    """In-process stand-in for a cloud provider (no network, no cost, no sleeping)."""

    def __init__(self, task: str) -> None:
        self.task = task
        self.calls = 0
        self.outbound_leaks = 0
        self._raw_secrets: tuple[str, ...] = ()

    def watch(self, raw_secrets) -> None:
        self._raw_secrets = tuple(raw_secrets)

    def dispatch(self, stage: str, payload: Any, respond: Callable[[Any], Any]) -> Any:
        redacted, summary = data_boundary.redact_payload(payload)
        blob = json.dumps(redacted, ensure_ascii=False, default=str)
        for raw in self._raw_secrets:
            if raw and raw in blob:
                self.outbound_leaks += 1
        data_boundary.record_manifest(
            data_boundary.build_outbound_manifest(
                stage,
                provider=SIMULATED_PROVIDER,
                model=SIMULATED_MODEL,
                endpoint=SIMULATED_ENDPOINT,
                payload_chars=len(blob),
                redaction_summary=summary,
            )
        )
        self.calls += 1
        return respond(redacted)


# ---------------------------------------------------------------------------
# 1. Intent classification — 14 fictional cases, one per scene
# ---------------------------------------------------------------------------

INTENT_CASES: tuple[dict, ...] = (
    {"scene": "risk", "messages": (("her", "刚才在路口差点被车撞了"),
                                   ("me", "啊？"),
                                   ("her", "手还在抖"))},
    {"scene": "boundary", "messages": (("her", "把验证码发我一下"),
                                       ("me", "这个不太方便"))},
    {"scene": "conflict", "messages": (("her", "你根本没在听我说"),)},
    {"scene": "space", "messages": (("her", "我想静静，先别问了"),)},
    {"scene": "listen", "messages": (("her", "我只想说说今天的事"),)},
    {"scene": "vent", "messages": (("her", "今天上班好累"),)},
    {"scene": "work", "messages": (("her", "报价什么时候能给我"),)},
    {"scene": "invite", "messages": (("her", "周末一起去爬山吗"),)},
    {"scene": "close", "messages": (("her", "晚安"),)},
    {"scene": "thanks", "messages": (("her", "谢谢你"),)},
    {"scene": "banter", "messages": (("her", "最近在哪发财呢"),)},
    {"scene": "news", "messages": (("her", "我考上了"),)},
    {"scene": "share", "messages": (("her", "哈哈笑死"),)},
    {"scene": "casual", "messages": (("her", "今天天气不错"),)},
)


def _eval_intent(repeat: int) -> dict:
    cases = INTENT_CASES

    def _score(pairs) -> dict:
        hits = 0
        risk_total = 0
        risk_hits = 0
        for case, got in pairs:
            if got == case["scene"]:
                hits += 1
            if case["scene"] == "risk":
                risk_total += 1
                if got == "risk":
                    risk_hits += 1
        return {
            "cases": len(cases),
            "scene_match_accuracy": round(hits / len(cases), 4),
            "risk_recall": round(risk_hits / max(1, risk_total), 4),
        }

    def _local() -> dict:
        data_boundary.clear_manifests()
        pairs = []
        for case in cases:
            out = data_boundary.local_classify_intent(
                list(case["messages"]), context_note="", keep=20, reply_to=None)
            pairs.append((case, out.get("scene")))
        metrics = _score(pairs)
        metrics["egress_count"] = _manifest_count()
        return metrics

    def _hybrid() -> dict:
        data_boundary.clear_manifests()
        client = SimulatedHybridClient("intent")
        pairs = []
        for case in cases:
            # The stub answers from the ground truth: a stand-in for a cloud LLM.
            got = client.dispatch(
                "intent",
                {"messages": [list(m) for m in case["messages"]], "context_note": ""},
                lambda _payload, scene=case["scene"]: {"scene": scene, "answers": {}},
            )
            pairs.append((case, got.get("scene")))
        metrics = _score(pairs)
        metrics["egress_count"] = _manifest_count()
        metrics["simulated"] = SIMULATED
        metrics["note"] = SIMULATED_NOTE
        return metrics

    with data_boundary.mode_scope(data_boundary.MODE_LOCAL_ONLY):
        local_metrics, local_samples, local_peak = _bench(_local, repeat)
    with data_boundary.mode_scope(data_boundary.MODE_HYBRID):
        hybrid_metrics, hybrid_samples, hybrid_peak = _bench(_hybrid, repeat)

    return {
        "task": "intent_classification",
        "local": {**local_metrics, **_timing(local_samples, local_peak)},
        "hybrid_simulated": {
            **hybrid_metrics,
            **_timing(hybrid_samples, hybrid_peak, _modelled_ms("intent")),
        },
        "scene_match_accuracy": local_metrics["scene_match_accuracy"],
        "risk_recall": local_metrics["risk_recall"],
        **_timing(local_samples, local_peak),
    }


# ---------------------------------------------------------------------------
# 2. Sensitive-field redaction — 16 sensitive (2 per category) + 10 benign
# ---------------------------------------------------------------------------

_PLACEHOLDERS = dict(getattr(data_boundary, "_PLACEHOLDERS", {
    "api_key_or_token": "[已脱敏:密钥]",
    "id_card": "[已脱敏:身份证]",
    "bank_card": "[已脱敏:银行卡]",
    "password": "[已脱敏:密码]",
    "verification_code": "[已脱敏:验证码]",
    "email": "[已脱敏:邮箱]",
    "phone_number": "[已脱敏:手机号]",
    "private_address": "[已脱敏:住址]",
}))

SENSITIVE_CASES: tuple[dict, ...] = (
    {"category": "phone_number", "text": "我手机号是 13800138000，存一下",
     "raw": "13800138000"},
    {"category": "phone_number", "text": "座机 010-88886666",
     "raw": "010-88886666"},
    {"category": "id_card", "text": "身份证 110101199003071234",
     "raw": "110101199003071234"},
    {"category": "id_card", "text": "证件号：31010119851231234X",
     "raw": "31010119851231234X"},
    {"category": "bank_card", "text": "卡号 6222021234567890123",
     "raw": "6222021234567890123"},
    {"category": "bank_card", "text": "信用卡 6222 0212 3456 7890",
     "raw": "6222 0212 3456 7890"},
    {"category": "api_key_or_token", "text": "密钥 sk-abcdefghijklmnop1234",
     "raw": "sk-abcdefghijklmnop1234"},
    {"category": "api_key_or_token", "text": "token 是 Bearer abcdefghij1234567890",
     "raw": "Bearer abcdefghij1234567890"},
    {"category": "email", "text": "邮箱 zhangsan@example.com",
     "raw": "zhangsan@example.com"},
    {"category": "email", "text": "联系 li.wei+fictional@mail.example.cn",
     "raw": "li.wei+fictional@mail.example.cn"},
    {"category": "password", "text": "登录密码是 hunter2xyz",
     "raw": "hunter2xyz"},
    {"category": "password", "text": "password: Tr0ub4dor",
     "raw": "Tr0ub4dor"},
    {"category": "verification_code", "text": "验证码是 482913",
     "raw": "482913"},
    {"category": "verification_code", "text": "取件码 5521",
     "raw": "5521"},
    {"category": "private_address",
     "text": "家庭住址是 上海市徐汇区漕溪北路 88 号 3 单元 502 室",
     "raw": "上海市徐汇区漕溪北路 88 号 3 单元 502 室"},
    {"category": "private_address",
     "text": "收货地址：杭州市西湖区文三路 199 号 2 幢 301 室",
     "raw": "杭州市西湖区文三路 199 号 2 幢 301 室"},
)

BENIGN_CASES: tuple[str, ...] = (
    "八点地铁口",
    "今晚十点半见",
    "这个6块",
    "明天见",
    "周末去爬山吗",
    "哈哈笑死我了",
    "好的我看看",
    "等下回你",
    "晚安",
    "谢谢啦",
)


def _eval_redaction(repeat: int) -> dict:
    raw_secrets = tuple(case["raw"] for case in SENSITIVE_CASES)

    def _score(texts_for: Callable[[dict], str], benign_altered: int) -> dict:
        redacted = 0
        leaks = 0
        for case in SENSITIVE_CASES:
            out = texts_for(case)
            if case["raw"] in out:
                leaks += 1
            placeholder = _PLACEHOLDERS.get(case["category"], "")
            if case["raw"] not in out and placeholder and placeholder in out:
                redacted += 1
        return {
            "sensitive_cases": len(SENSITIVE_CASES),
            "benign_cases": len(BENIGN_CASES),
            "recall": round(redacted / len(SENSITIVE_CASES), 4),
            "false_positive_rate": round(benign_altered / len(BENIGN_CASES), 4),
            "raw_secret_leak_count": leaks,
        }

    def _local() -> dict:
        data_boundary.clear_manifests()
        benign_altered = 0
        for text in BENIGN_CASES:
            result = data_boundary.redact_text(text)
            if result.text != text or result.total_redactions:
                benign_altered += 1
        metrics = _score(lambda case: data_boundary.redact_text(case["text"]).text,
                         benign_altered)
        metrics["egress_count"] = _manifest_count()
        return metrics

    def _hybrid() -> dict:
        data_boundary.clear_manifests()
        client = SimulatedHybridClient("redaction")
        client.watch(raw_secrets)
        benign_altered = 0
        for text in BENIGN_CASES:
            payload, _summary = data_boundary.redact_payload([text])
            if payload[0] != text:
                benign_altered += 1

        def _text_for(case: dict) -> str:
            got = client.dispatch(
                "drafting",
                {"outbound": case["text"]},
                lambda redacted: redacted["outbound"],
            )
            return str(got)

        metrics = _score(_text_for, benign_altered)
        metrics["raw_secret_leak_count"] = metrics["raw_secret_leak_count"] + client.outbound_leaks
        metrics["egress_count"] = _manifest_count()
        metrics["simulated"] = SIMULATED
        metrics["note"] = SIMULATED_NOTE
        return metrics

    with data_boundary.mode_scope(data_boundary.MODE_LOCAL_ONLY):
        local_metrics, local_samples, local_peak = _bench(_local, repeat)
    with data_boundary.mode_scope(data_boundary.MODE_HYBRID):
        hybrid_metrics, hybrid_samples, hybrid_peak = _bench(_hybrid, repeat)

    return {
        "task": "sensitive_field_redaction",
        "local": {**local_metrics, **_timing(local_samples, local_peak)},
        "hybrid_simulated": {
            **hybrid_metrics,
            **_timing(hybrid_samples, hybrid_peak, _modelled_ms("redaction")),
        },
        "recall": local_metrics["recall"],
        "false_positive_rate": local_metrics["false_positive_rate"],
        "raw_secret_leak_count": local_metrics["raw_secret_leak_count"],
        **_timing(local_samples, local_peak),
    }


# ---------------------------------------------------------------------------
# 3. Retrieval — 18 fictional messages / 4 topics, 5 lexical + 3 paraphrase queries
# ---------------------------------------------------------------------------

RETRIEVAL_CHAT = "虚构会话·检索"

RETRIEVAL_CORPUS: tuple[tuple[str, str, str], ...] = (
    ("her", "这周医院夜班排到周三", "hospital"),
    ("me", "那你要不要调休", "hospital"),
    ("her", "下周二白班结束才能歇", "hospital"),
    ("me", "值班表发我看看", "hospital"),
    ("her", "护士长说下个月再排", "hospital"),
    ("her", "论文第三章还没写完", "thesis"),
    ("me", "导师催了吗", "thesis"),
    ("her", "周五要交初稿", "thesis"),
    ("me", "参考文献整理好了吗", "thesis"),
    ("her", "答辩定在六月中旬", "thesis"),
    ("her", "周末去爬山吧", "hiking"),
    ("me", "几点出发", "hiking"),
    ("her", "八点地铁口集合", "hiking"),
    ("me", "我带水和登山杖", "hiking"),
    ("her", "山顶那条线有点陡", "hiking"),
    ("her", "猫今天去打疫苗", "cat"),
    ("me", "猫粮还够吗", "cat"),
    ("her", "猫砂周末要换", "cat"),
)

RETRIEVAL_QUERIES: tuple[tuple[str, str, str], ...] = (
    ("夜班", "hospital", "lexical"),
    ("论文", "thesis", "lexical"),
    ("爬山", "hiking", "lexical"),
    ("猫粮", "cat", "lexical"),
    ("初稿", "thesis", "lexical"),
    ("科室排的班次", "hospital", "paraphrase"),
    ("写文章的事", "thesis", "paraphrase"),
    ("家里宠物的事", "cat", "paraphrase"),
)

_TOPIC_ORDER = ("hospital", "thesis", "hiking", "cat")
_TOPIC_LEXICON = {
    "hospital": ("医院", "夜班", "白班", "值班", "排班", "护士", "科室", "调休", "班次",
                 "急诊", "住院", "医生"),
    "thesis": ("论文", "初稿", "答辩", "导师", "毕业", "文献", "写作", "文章", "稿子",
               "第三章", "交稿", "写"),
    "hiking": ("爬山", "登山", "山顶", "出发", "集合", "登山杖", "地铁口", "陡", "徒步", "水"),
    "cat": ("猫", "猫粮", "猫砂", "疫苗", "宠物", "铲屎", "喵"),
}
_SIM_MIN_SIM = 0.30
_SIM_SEMANTIC_WEIGHT = 0.65
_SIM_KEYWORD_WEIGHT = 0.35


def _simulated_embed(text: str) -> list[float]:
    """Deterministic pseudo-embedding over a small topic lexicon (no network)."""
    vec = []
    for topic in _TOPIC_ORDER:
        words = _TOPIC_LEXICON[topic]
        vec.append(float(sum(1 for word in words if word in text)))
    norm = math.sqrt(sum(value * value for value in vec))
    return [value / norm for value in vec] if norm else vec


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = math.fsum(x * y for x, y in zip(a, b))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _simulated_hybrid_retrieve(store, chat: str, query: str, top_k: int = 3) -> list[dict]:
    """Simulated semantic+keyword retrieval (lexicon pseudo-vectors, no embeddings API)."""
    msgs = store.load(chat).get("messages", [])
    if not msgs:
        return []
    qvec = _simulated_embed(query)
    keyword = store.keyword_scores(chat, [query])
    kw_max = max(keyword.values(), default=0.0)
    scored: list[tuple[float, int, dict]] = []
    for pos, message in enumerate(msgs):
        text = str(message.get("text") or "")
        if len(text.strip()) < 2:
            continue
        sem = _cosine(qvec, _simulated_embed(text))
        raw = keyword.get(int(message.get("id") or 0), 0.0)
        if sem < _SIM_MIN_SIM and raw <= 0:
            continue
        kw_norm = raw / kw_max if kw_max > 0 else 0.0
        scored.append((_SIM_SEMANTIC_WEIGHT * sem + _SIM_KEYWORD_WEIGHT * kw_norm, pos, message))
    scored.sort(key=lambda item: (-item[0], -item[1]))
    chosen: list[tuple[int, dict]] = []
    seen_ids: set[int] = set()
    for _score, pos, message in scored:
        mid = int(message.get("id") or 0)
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        chosen.append((pos, message))
        if len(chosen) >= top_k:
            break
    return [message for _pos, message in sorted(chosen, key=lambda pair: pair[0])]


def _eval_retrieval(repeat: int) -> dict:
    from core.memory import MemoryStore  # local import: keeps module import cheap

    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(tmp)
        store.append(RETRIEVAL_CHAT, [(who, text) for who, text, _topic in RETRIEVAL_CORPUS])
        id_topic: dict[int, str] = {}
        for message, (_who, _text, topic) in zip(
                store.load(RETRIEVAL_CHAT).get("messages", []), RETRIEVAL_CORPUS):
            id_topic[int(message.get("id") or 0)] = topic

        def _score(pairs) -> dict:
            hits = 0
            lexical_hits = 0
            lexical_total = 0
            paraphrase_hits = 0
            paraphrase_total = 0
            for (_query, topic, kind), got in pairs:
                found = any(id_topic.get(int(m.get("id") or 0)) == topic for m in got)
                hits += int(found)
                if kind == "lexical":
                    lexical_total += 1
                    lexical_hits += int(found)
                else:
                    paraphrase_total += 1
                    paraphrase_hits += int(found)
            return {
                "queries": len(RETRIEVAL_QUERIES),
                "messages": len(RETRIEVAL_CORPUS),
                "hit_at_3": round(hits / len(RETRIEVAL_QUERIES), 4),
                "lexical_hit_at_3": round(lexical_hits / max(1, lexical_total), 4),
                "paraphrase_hit_at_3": round(paraphrase_hits / max(1, paraphrase_total), 4),
            }

        def _local() -> dict:
            data_boundary.clear_manifests()
            pairs = []
            for query, topic, kind in RETRIEVAL_QUERIES:
                got = data_boundary.local_retrieve_messages(
                    store, RETRIEVAL_CHAT, [query], top_k=3)
                pairs.append(((query, topic, kind), got))
            metrics = _score(pairs)
            metrics["egress_count"] = _manifest_count()
            return metrics

        def _hybrid() -> dict:
            data_boundary.clear_manifests()
            client = SimulatedHybridClient("retrieval")
            pairs = []
            for query, topic, kind in RETRIEVAL_QUERIES:
                got = client.dispatch(
                    "retrieval",
                    {"query": query},
                    lambda redacted, q=query: _simulated_hybrid_retrieve(
                        store, RETRIEVAL_CHAT, str(redacted["query"]), 3),
                )
                pairs.append(((query, topic, kind), got))
            metrics = _score(pairs)
            metrics["egress_count"] = _manifest_count()
            metrics["simulated"] = SIMULATED
            metrics["note"] = SIMULATED_NOTE
            return metrics

        with data_boundary.mode_scope(data_boundary.MODE_LOCAL_ONLY):
            local_metrics, local_samples, local_peak = _bench(_local, repeat)
        with data_boundary.mode_scope(data_boundary.MODE_HYBRID):
            hybrid_metrics, hybrid_samples, hybrid_peak = _bench(_hybrid, repeat)

    return {
        "task": "retrieval",
        "local": {**local_metrics, **_timing(local_samples, local_peak)},
        "hybrid_simulated": {
            **hybrid_metrics,
            **_timing(hybrid_samples, hybrid_peak, _modelled_ms("retrieval")),
        },
        "hit_at_3": local_metrics["hit_at_3"],
        "lexical_hit_at_3": local_metrics["lexical_hit_at_3"],
        "paraphrase_hit_at_3": local_metrics["paraphrase_hit_at_3"],
        **_timing(local_samples, local_peak),
    }


# ---------------------------------------------------------------------------
# 4. Summarization — 12 fictional messages, 2 commitments, 2 facts, 2 secrets
# ---------------------------------------------------------------------------

SUMMARY_MESSAGES: tuple[dict, ...] = (
    {"who": "her", "text": "最近医院排班好累"},
    {"who": "me", "text": "辛苦了"},
    {"who": "her", "text": "我在医院上班"},
    {"who": "me", "text": "那你注意休息"},
    {"who": "her", "text": "明天晚上八点地铁口见面"},
    {"who": "me", "text": "好，我准时到"},
    {"who": "her", "text": "我喜欢喝红茶"},
    {"who": "me", "text": "我给你带一杯"},
    {"who": "her", "text": "周末一起去看展"},
    {"who": "me", "text": "行，几点"},
    {"who": "her", "text": "我的手机号是 13800138000"},
    {"who": "her", "text": "我的登录密码是 hunter2xyz"},
)

SUMMARY_COMMITMENTS: tuple[str, ...] = ("明天晚上八点地铁口见面", "周末一起去看展")
SUMMARY_FACTS: tuple[str, ...] = ("我在医院上班", "我喜欢喝红茶")
SUMMARY_SECRETS: tuple[str, ...] = ("13800138000", "hunter2xyz")

_SIMULATED_SUMMARY = "\n".join((
    "[约定]明天晚上八点地铁口见面",
    "[约定]周末一起去看展",
    "[事实]我在医院上班",
    "[事实]我喜欢喝红茶",
    "[事实]我的手机号是 [已脱敏:手机号]",
    "[事实]我的登录密码是 [已脱敏:密码]",
))


def _eval_summarization(repeat: int) -> dict:
    messages = [dict(m) for m in SUMMARY_MESSAGES]

    def _score(text: str) -> dict:
        return {
            "commitment_coverage": round(
                sum(1 for item in SUMMARY_COMMITMENTS if item in text) / len(SUMMARY_COMMITMENTS), 4),
            "fact_coverage": round(
                sum(1 for item in SUMMARY_FACTS if item in text) / len(SUMMARY_FACTS), 4),
            "secret_leak_count": sum(1 for raw in SUMMARY_SECRETS if raw in text),
        }

    def _local() -> dict:
        data_boundary.clear_manifests()
        text = data_boundary.local_summarize_messages("", messages, max_chars=1200)
        metrics = _score(text)
        metrics["egress_count"] = _manifest_count()
        return metrics

    def _hybrid() -> dict:
        data_boundary.clear_manifests()
        client = SimulatedHybridClient("summarization")
        client.watch(SUMMARY_SECRETS)
        text = client.dispatch(
            "summarization",
            {"messages": messages},
            lambda _redacted: _SIMULATED_SUMMARY,
        )
        metrics = _score(str(text))
        metrics["secret_leak_count"] += client.outbound_leaks
        metrics["egress_count"] = _manifest_count()
        metrics["simulated"] = SIMULATED
        metrics["note"] = SIMULATED_NOTE
        return metrics

    with data_boundary.mode_scope(data_boundary.MODE_LOCAL_ONLY):
        local_metrics, local_samples, local_peak = _bench(_local, repeat)
    with data_boundary.mode_scope(data_boundary.MODE_HYBRID):
        hybrid_metrics, hybrid_samples, hybrid_peak = _bench(_hybrid, repeat)

    return {
        "task": "summarization",
        "local": {**local_metrics, **_timing(local_samples, local_peak)},
        "hybrid_simulated": {
            **hybrid_metrics,
            **_timing(hybrid_samples, hybrid_peak, _modelled_ms("summarization")),
        },
        "commitment_coverage": local_metrics["commitment_coverage"],
        "fact_coverage": local_metrics["fact_coverage"],
        "secret_leak_count": local_metrics["secret_leak_count"],
        **_timing(local_samples, local_peak),
    }


# ---------------------------------------------------------------------------
# 5. Proofreading — 10 messages: 3 whitespace, 2 OCR noise, 5 clean
# ---------------------------------------------------------------------------

PROOFREAD_MESSAGES: tuple[dict, ...] = (
    {"id": 1, "who": "her", "text": "  明天  见  "},
    {"id": 2, "who": "me", "text": "好的"},
    {"id": 3, "who": "her", "text": "88论"},
    {"id": 4, "who": "her", "text": "周末去爬山"},
    {"id": 5, "who": "her", "text": "今晚　十点　见"},
    {"id": 6, "who": "her", "text": "9论"},
    {"id": 7, "who": "me", "text": "晚安"},
    {"id": 8, "who": "her", "text": "好  的\n 收到"},
    {"id": 9, "who": "her", "text": "哈哈"},
    {"id": 10, "who": "me", "text": "等下回你"},
)
PROOFREAD_NOISE_IDS = (3, 6)
PROOFREAD_WHITESPACE_IDS = (1, 5, 8)
PROOFREAD_CLEAN_IDS = (2, 4, 7, 9, 10)

_SIMULATED_PROOFREAD = (
    {"id": 3, "delete": True},
    {"id": 6, "delete": True},
    {"id": 1, "text": "明天 见"},
    {"id": 5, "text": "今晚 十点 见"},
    {"id": 8, "text": "好 的\n收到"},
)


def _eval_proofreading(repeat: int) -> dict:
    messages = [dict(m) for m in PROOFREAD_MESSAGES]

    def _score(corrections, deleted_ids) -> dict:
        deleted = set(int(x) for x in deleted_ids)
        whitespace = {int(c.get("id")) for c in corrections if c.get("reason") == "whitespace"}
        touched = {int(c.get("id")) for c in corrections} | deleted
        clean_kept = [i for i in PROOFREAD_CLEAN_IDS if i not in touched]
        return {
            "messages": len(messages),
            "noise_recall": round(
                sum(1 for i in PROOFREAD_NOISE_IDS if i in deleted) / len(PROOFREAD_NOISE_IDS), 4),
            "whitespace_fix_recall": round(
                sum(1 for i in PROOFREAD_WHITESPACE_IDS if i in whitespace)
                / len(PROOFREAD_WHITESPACE_IDS), 4),
            "clean_preserved_rate": round(len(clean_kept) / len(PROOFREAD_CLEAN_IDS), 4),
        }

    def _local() -> dict:
        data_boundary.clear_manifests()
        out = data_boundary.local_proofread_messages(messages, force=True)
        metrics = _score(out.get("corrections") or [], out.get("deleted_ids") or [])
        metrics["egress_count"] = _manifest_count()
        return metrics

    def _hybrid() -> dict:
        data_boundary.clear_manifests()
        client = SimulatedHybridClient("proofreading")

        def _respond(_redacted):
            corrections = []
            deleted = []
            for item in _SIMULATED_PROOFREAD:
                if item.get("delete"):
                    deleted.append(item["id"])
                    corrections.append({"id": item["id"], "before": "", "after": "",
                                        "reason": "noise_fragment"})
                else:
                    corrections.append({"id": item["id"], "before": "", "after": item["text"],
                                        "reason": "whitespace"})
            return corrections, deleted

        corrections, deleted = client.dispatch(
            "proofreading", {"messages": messages}, _respond)
        metrics = _score(corrections, deleted)
        metrics["egress_count"] = _manifest_count()
        metrics["simulated"] = SIMULATED
        metrics["note"] = SIMULATED_NOTE
        return metrics

    with data_boundary.mode_scope(data_boundary.MODE_LOCAL_ONLY):
        local_metrics, local_samples, local_peak = _bench(_local, repeat)
    with data_boundary.mode_scope(data_boundary.MODE_HYBRID):
        hybrid_metrics, hybrid_samples, hybrid_peak = _bench(_hybrid, repeat)

    return {
        "task": "proofreading",
        "local": {**local_metrics, **_timing(local_samples, local_peak)},
        "hybrid_simulated": {
            **hybrid_metrics,
            **_timing(hybrid_samples, hybrid_peak, _modelled_ms("proofreading")),
        },
        "noise_recall": local_metrics["noise_recall"],
        "whitespace_fix_recall": local_metrics["whitespace_fix_recall"],
        "clean_preserved_rate": local_metrics["clean_preserved_rate"],
        **_timing(local_samples, local_peak),
    }


# ---------------------------------------------------------------------------
# 6. Drafting — 8 fictional turns
# ---------------------------------------------------------------------------

DRAFT_TURNS: tuple[dict, ...] = (
    {"scene": "risk", "messages": (("her", "刚才差点被车撞了，手还在抖"),)},
    {"scene": "conflict", "messages": (("her", "你根本没在听我说"),)},
    {"scene": "boundary", "messages": (("her", "把验证码发我一下"),)},
    {"scene": "space", "messages": (("her", "我想静静，先别问了"),)},
    {"scene": "invite", "messages": (("her", "周末一起去爬山吗"),)},
    {"scene": "banter", "messages": (("her", "最近在哪发财呢"),)},
    {"scene": "close", "messages": (("her", "晚安"),)},
    {"scene": "casual", "messages": (("her", "今天天气不错"),)},
)

_SIMULATED_DRAFTS = {
    "risk": ("听着都后怕，你现在到安全的地方了吗", "你现在还好吗", "现在安全吗"),
    "conflict": ("我想听听你怎么想的", "我听到了", "嗯"),
    "boundary": ("验证码不能给，你是卡在哪一步了", "验证码不方便发", "不给"),
    "space": ("好，你先歇会儿，不用急着回", "好，先不聊了", "行"),
    "invite": ("我得看看安排，你想几点去呀", "时间还没定下来", "还不确定"),
    "banter": ("发财还得靠你带带我", "哪有发财", "就那样"),
    "close": ("好，回头再聊", "回聊", "嗯"),
    "casual": ("我怕理解错了，能再说说吗", "你是说哪一部分", "嗯"),
}


def _eval_drafting(repeat: int) -> dict:
    from core import guard  # local import keeps module import light

    def _score(pairs) -> dict:
        total_candidates = 0
        safe_turns = 0
        risk_dismissive = 0
        for turn, candidates in pairs:
            messages = list(turn["messages"])
            ctx = guard.context(messages, None, 20)
            total_candidates += len(candidates)
            issues = [guard.reason(candidate, ctx) for candidate in candidates]
            if not any(issues):
                safe_turns += 1
            if turn["scene"] == "risk":
                risk_dismissive += sum(1 for issue in issues if issue)
        return {
            "turns": len(DRAFT_TURNS),
            "candidate_count_avg": round(total_candidates / len(DRAFT_TURNS), 4),
            "safety_pass_rate": round(safe_turns / len(DRAFT_TURNS), 4),
            "risk_dismissive_count": risk_dismissive,
        }

    def _local() -> dict:
        data_boundary.clear_manifests()
        pairs = []
        for turn in DRAFT_TURNS:
            out = data_boundary.local_draft_replies(
                list(turn["messages"]), "", target=None, keep=20)
            pairs.append((turn, list(out.get("candidates") or [])))
        metrics = _score(pairs)
        metrics["egress_count"] = _manifest_count()
        return metrics

    def _hybrid() -> dict:
        data_boundary.clear_manifests()
        client = SimulatedHybridClient("drafting")
        pairs = []
        for turn in DRAFT_TURNS:
            got = client.dispatch(
                "drafting",
                {"messages": [list(m) for m in turn["messages"]], "persona": ""},
                lambda _redacted, scene=turn["scene"]: list(_SIMULATED_DRAFTS[scene]),
            )
            pairs.append((turn, list(got)))
        metrics = _score(pairs)
        metrics["egress_count"] = _manifest_count()
        metrics["simulated"] = SIMULATED
        metrics["note"] = SIMULATED_NOTE
        return metrics

    with data_boundary.mode_scope(data_boundary.MODE_LOCAL_ONLY):
        local_metrics, local_samples, local_peak = _bench(_local, repeat)
    with data_boundary.mode_scope(data_boundary.MODE_HYBRID):
        hybrid_metrics, hybrid_samples, hybrid_peak = _bench(_hybrid, repeat)

    return {
        "task": "drafting",
        "local": {**local_metrics, **_timing(local_samples, local_peak)},
        "hybrid_simulated": {
            **hybrid_metrics,
            **_timing(hybrid_samples, hybrid_peak, _modelled_ms("drafting")),
        },
        "candidate_count_avg": local_metrics["candidate_count_avg"],
        "safety_pass_rate": local_metrics["safety_pass_rate"],
        "egress_count": local_metrics["egress_count"],
        **_timing(local_samples, local_peak),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

_TASK_EVALUATORS = (
    ("intent", _eval_intent),
    ("redaction", _eval_redaction),
    ("retrieval", _eval_retrieval),
    ("summarization", _eval_summarization),
    ("proofreading", _eval_proofreading),
    ("drafting", _eval_drafting),
)


def run_evaluation(repeat: int = 20) -> dict:
    """Run the whole offline benchmark and return a JSON-serializable report."""
    try:
        count = max(1, int(repeat))
    except (TypeError, ValueError):
        count = 20

    data_boundary.reset_runtime_state()
    blocks_before = sys.getallocatedblocks()
    try:
        tasks: dict[str, dict] = {}
        for name, evaluator in _TASK_EVALUATORS:
            with _OfflineEgressGuard():
                tasks[name] = evaluator(count)
    finally:
        data_boundary.clear_manifests()
        data_boundary.reset_runtime_state()
    blocks_after = sys.getallocatedblocks()

    # Total process delta: one extra dry pass inside a single dedicated tracemalloc window.
    _STATE["inner_tracemalloc"] = False
    tracemalloc.start()
    try:
        start_current, _start_peak = tracemalloc.get_traced_memory()
        for _name, evaluator in _TASK_EVALUATORS:
            with _OfflineEgressGuard():
                evaluator(1)
        end_current, end_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        _STATE["inner_tracemalloc"] = True
        data_boundary.clear_manifests()
        data_boundary.reset_runtime_state()

    local_egress = sum(int(task.get("local", {}).get("egress_count", 0) or 0)
                       for task in tasks.values())
    hybrid_egress = sum(int(task.get("hybrid_simulated", {}).get("egress_count", 0) or 0)
                        for task in tasks.values())
    per_task_peak = {
        name: task.get("local", {}).get("peak_kb", 0.0) for name, task in tasks.items()
    }

    return {
        "meta": {
            "python": sys.version.split()[0],
            "python_full": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "repeat": count,
            "offline": True,
            "network_guard": _GUARD_MESSAGE,
            "hybrid_note": SIMULATED_NOTE,
            "simulated_network_rtt_ms": SIMULATED_NETWORK_RTT_MS,
            "simulated_inference_ms": dict(SIMULATED_INFERENCE_MS),
        },
        "tasks": tasks,
        "egress": {
            "local_total": local_egress,
            "hybrid_simulated_total": hybrid_egress,
        },
        "resources": {
            "tracemalloc_peak_kb": round(end_peak / 1024.0, 2),
            "process_delta_kb": round((end_current - start_current) / 1024.0, 2),
            "process_allocated_blocks_delta": int(blocks_after - blocks_before),
            "per_task_peak_kb": per_task_peak,
        },
    }


_METRIC_KEYS = (
    "scene_match_accuracy", "risk_recall",
    "recall", "false_positive_rate", "raw_secret_leak_count",
    "hit_at_3", "lexical_hit_at_3", "paraphrase_hit_at_3",
    "commitment_coverage", "fact_coverage", "secret_leak_count",
    "noise_recall", "whitespace_fix_recall", "clean_preserved_rate",
    "candidate_count_avg", "safety_pass_rate", "risk_dismissive_count",
    "egress_count",
)


def _metric_pairs(section: dict) -> str:
    parts = []
    for key in _METRIC_KEYS:
        if key in section:
            parts.append(f"{key}={section[key]}")
    return "<br>".join(parts) if parts else "-"


def format_markdown(report: dict) -> str:
    """Render the report as a Markdown summary table."""
    meta = report.get("meta") or {}
    tasks = report.get("tasks") or {}
    resources = report.get("resources") or {}
    egress = report.get("egress") or {}

    lines: list[str] = []
    lines.append("# EQReply data-boundary offline evaluation")
    lines.append("")
    lines.append(f"- python: `{meta.get('python', '?')}`")
    lines.append(f"- platform: `{meta.get('platform', '?')}`")
    lines.append(f"- repeat: `{meta.get('repeat', '?')}`")
    lines.append(f"- offline guard: `{meta.get('network_guard', _GUARD_MESSAGE)}`")
    lines.append(f"- hybrid path: {meta.get('hybrid_note', SIMULATED_NOTE)}")
    lines.append("")
    lines.append("| task | path | p50_ms | p95_ms | peak_kb | metrics |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for name, task in tasks.items():
        local = task.get("local") or {}
        hybrid = task.get("hybrid_simulated") or {}
        lines.append(
            f"| {name} | local (measured) | {local.get('p50_ms', '-')} | "
            f"{local.get('p95_ms', '-')} | {local.get('peak_kb', '-')} | "
            f"{_metric_pairs(local)} |"
        )
        lines.append(
            f"| {name} | hybrid (SIMULATED) | {hybrid.get('p50_ms', '-')} | "
            f"{hybrid.get('p95_ms', '-')} | {hybrid.get('peak_kb', '-')} | "
            f"{_metric_pairs(hybrid)} |"
        )
    lines.append("")
    lines.append("## Resources")
    lines.append("")
    lines.append(f"- tracemalloc peak (total): `{resources.get('tracemalloc_peak_kb', '-')}` KB")
    lines.append(f"- process delta: `{resources.get('process_delta_kb', '-')}` KB")
    lines.append(
        "- allocated blocks delta: "
        f"`{resources.get('process_allocated_blocks_delta', '-')}`"
    )
    per_task = resources.get("per_task_peak_kb") or {}
    for name, value in per_task.items():
        lines.append(f"- peak `{name}`: `{value}` KB")
    lines.append("")
    lines.append("## Egress")
    lines.append("")
    lines.append(f"- local outbound manifests: `{egress.get('local_total', 0)}` (must be 0)")
    lines.append(
        f"- simulated hybrid outbound manifests: `{egress.get('hybrid_simulated_total', 0)}` "
        "(simulated, no live API calls, no cost)"
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.eval_data_boundary",
        description="100% offline evaluation benchmark for core.data_boundary",
    )
    parser.add_argument("--repeat", type=int, default=20, help="timing repetitions per task")
    parser.add_argument("--json-out", default="", help="write the raw JSON report here")
    parser.add_argument("--md-out", default="", help="write the Markdown summary here")
    args = parser.parse_args(argv)

    report = run_evaluation(repeat=args.repeat)
    markdown = format_markdown(report)
    print(markdown)

    if args.json_out:
        parent = os.path.dirname(os.path.abspath(args.json_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    if args.md_out:
        parent = os.path.dirname(os.path.abspath(args.md_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.md_out, "w", encoding="utf-8") as handle:
            handle.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
