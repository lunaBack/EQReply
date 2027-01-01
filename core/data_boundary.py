"""Local-first data boundary: egress policy, redaction, outbound manifests, local fallbacks.

Stdlib only at module top; project modules (``core.providers``, ``core.guard``,
``core.tone``, ``core.fast``) are imported lazily so this module never fails to
import when those are missing.
"""

from __future__ import annotations

import os
import re
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator, Sequence

__all__ = [
    "MODE_LOCAL_ONLY",
    "MODE_HYBRID",
    "VALID_MODES",
    "PIPELINE_STAGES",
    "CLOUD_ELIGIBLE_STAGES",
    "LocalOnlyEgressError",
    "normalize_mode",
    "normalize_cloud_stages",
    "STAGE_INVENTORY",
    "get_mode",
    "get_cloud_stages",
    "set_mode",
    "reset_runtime_state",
    "mode_scope",
    "stage_destination",
    "allows_cloud",
    "local_only_egress_disabled",
    "sanitize_endpoint",
    "require_cloud_allowed",
    "RedactionResult",
    "redact_text",
    "redact_payload",
    "OutboundManifest",
    "build_outbound_manifest",
    "record_manifest",
    "recent_manifests",
    "clear_manifests",
    "local_classify_intent",
    "local_summarize_messages",
    "local_proofread_messages",
    "local_draft_replies",
    "local_retrieve_messages",
]

# ---------------------------------------------------------------------------
# 1. Constants
# ---------------------------------------------------------------------------

MODE_LOCAL_ONLY = "local_only"
MODE_HYBRID = "hybrid"
VALID_MODES = (MODE_LOCAL_ONLY, MODE_HYBRID)

PIPELINE_STAGES = ("ocr", "intent", "summarization", "proofreading", "retrieval", "drafting")
CLOUD_ELIGIBLE_STAGES = ("intent", "summarization", "proofreading", "retrieval", "drafting")


class LocalOnlyEgressError(RuntimeError):
    """Raised when a stage tries to leave the machine while local-only is enforced."""

    def __init__(self, stage: str, endpoint: str = "") -> None:
        self.stage = stage
        self.endpoint = endpoint
        super().__init__(
            f"stage={stage!r} 当前为本地模式，禁止出网 (endpoint={endpoint!r})"
        )


# ---------------------------------------------------------------------------
# 2. Normalization
# ---------------------------------------------------------------------------


def normalize_mode(value: Any, *, default: str = MODE_HYBRID) -> str:
    """Normalize a mode value; unknown values fail closed to local-only."""
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return default
        if text in VALID_MODES:
            return text
        return MODE_LOCAL_ONLY
    return MODE_LOCAL_ONLY


def normalize_cloud_stages(stages: Any) -> tuple[str, ...]:
    """Keep unique cloud-eligible stages in canonical order; ``ocr`` is never allowed."""
    if stages is None:
        return CLOUD_ELIGIBLE_STAGES
    if isinstance(stages, str):
        stages = [stages]
    try:
        candidates = list(stages)
    except TypeError:
        return CLOUD_ELIGIBLE_STAGES
    wanted = set()
    for item in candidates:
        if isinstance(item, str):
            name = item.strip().lower()
            if name in CLOUD_ELIGIBLE_STAGES:
                wanted.add(name)
    return tuple(stage for stage in CLOUD_ELIGIBLE_STAGES if stage in wanted)


# ---------------------------------------------------------------------------
# 3. Stage inventory
# ---------------------------------------------------------------------------

STAGE_INVENTORY: dict[str, dict[str, object]] = {
    "ocr": {
        "stage": "ocr",
        "label_zh": "截图文字识别",
        "description_zh": "把聊天截图识别成文本，原始图像与识别结果都留在本机。",
        "local_component": "app/worker.py（RapidOCR 3.x / PP-OCRv6）",
        "cloud_component": "无（该阶段永不出网）",
        "local_destination": "local",
        "hybrid_destination": "local",
        "always_local": True,
        "outbound_fields": [],
        "excluded_fields": ["raw_frame_rgb", "window_screenshot", "debug_frame_bytes"],
        "local_fallback_zh": "OCR 始终在本机执行，不存在云端回退。",
    },
    "intent": {
        "stage": "intent",
        "label_zh": "意图与场景判断",
        "description_zh": "判断对方这句话的字面问题、真实意图、风险等级与是否该现在回。",
        "local_component": "core/tone.py + core/guard.py（本地）",
        "cloud_component": "core/jev_client.py（OpenRouter 或 TypeSafe）",
        "local_destination": "local",
        "hybrid_destination": "cloud",
        "always_local": False,
        "outbound_fields": [
            "recent_messages",
            "context_note",
            "memory_summary",
            "reply_to",
            "persona(stage_c_only)",
        ],
        "excluded_fields": ["api_key", "token", "id_card", "bank_card", "password", "address"],
        "local_fallback_zh": "云端不可用时改用本地启发式判定，结论保守处理。",
    },
    "summarization": {
        "stage": "summarization",
        "label_zh": "对话摘要",
        "description_zh": "把历史对话压缩成约定与事实要点，供后续回复参考。",
        "local_component": "local_summarize_messages（本地）",
        "cloud_component": "core/memory.py:summarize_messages",
        "local_destination": "local",
        "hybrid_destination": "cloud",
        "always_local": False,
        "outbound_fields": ["previous_summary_numbered", "message_batch_max_60_x_500"],
        "excluded_fields": ["api_key", "token", "id_card", "bank_card", "password", "address"],
        "local_fallback_zh": "云端不可用时保留旧摘要并追加本地抽取的约定/事实行。",
    },
    "proofreading": {
        "stage": "proofreading",
        "label_zh": "消息清洗与校对",
        "description_zh": "清理空白与无意义短碎片，修正明显错字。",
        "local_component": "local_proofread_messages（本地）",
        "cloud_component": "core/memory.py:proofread_archive",
        "local_destination": "local",
        "hybrid_destination": "cloud",
        "always_local": False,
        "outbound_fields": ["archive_window_messages", "ocr_variants"],
        "excluded_fields": ["api_key", "token", "id_card", "bank_card", "password", "address"],
        "local_fallback_zh": "云端不可用时只做空白规整与噪声片段删除，不改写语义。",
    },
    "retrieval": {
        "stage": "retrieval",
        "label_zh": "相关消息检索",
        "description_zh": "从本地消息库中召回与当前话题相关的历史片段。",
        "local_component": "MemoryStore.retrieve（关键词，本地）",
        "cloud_component": "core/semantic.py OpenRouter /embeddings",
        "local_destination": "local",
        "hybrid_destination": "cloud",
        "always_local": False,
        "outbound_fields": ["query_text", "archive_messages_missing_cache"],
        "excluded_fields": ["api_key", "token", "id_card", "bank_card", "password", "address"],
        "local_fallback_zh": "云端不可用时直接使用本地检索结果，不做重排。",
    },
    "drafting": {
        "stage": "drafting",
        "label_zh": "回复起草",
        "description_zh": "生成候选回复并选出最合适的一条。",
        "local_component": "core/fast.py:local_options + core/guard.py（本地）",
        "cloud_component": "core/fast.py & core/draft.py -> core/llm.py",
        "local_destination": "local",
        "hybrid_destination": "cloud",
        "always_local": False,
        "outbound_fields": [
            "recent_messages",
            "persona",
            "context_note",
            "memory_summary",
            "relevant_history",
            "voice_hint",
            "contact_confirmed_fields",
            "sample_block_if_confirmed",
        ],
        "excluded_fields": [
            "raw_screenshot",
            "full_archive",
            "api_keys",
            "contact_local_note",
            "unconfirmed_candidates",
            "unconfirmed_samples",
        ],
        "local_fallback_zh": "云端不可用时使用本地模板护栏生成保守回复。",
    },
}


# ---------------------------------------------------------------------------
# 4. Runtime state (thread-safe)
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_mode = MODE_HYBRID
_cloud_stages: tuple[str, ...] = CLOUD_ELIGIBLE_STAGES
_manifests: deque = deque(maxlen=100)


def get_mode() -> str:
    with _LOCK:
        return _mode


def get_cloud_stages() -> tuple[str, ...]:
    with _LOCK:
        return _cloud_stages


def set_mode(mode: Any, *, cloud_stages: Any = None) -> tuple[str, tuple[str, ...]]:
    """Set the runtime mode (and optionally the cloud-eligible stages)."""
    global _mode, _cloud_stages
    new_mode = normalize_mode(mode)
    with _LOCK:
        _mode = new_mode
        if cloud_stages is not None:
            _cloud_stages = normalize_cloud_stages(cloud_stages)
        return _mode, _cloud_stages


def reset_runtime_state() -> None:
    global _mode, _cloud_stages
    with _LOCK:
        _mode = MODE_HYBRID
        _cloud_stages = CLOUD_ELIGIBLE_STAGES
        _manifests.clear()


@contextmanager
def mode_scope(mode: Any, *, cloud_stages: Any = None) -> Iterator[tuple[str, tuple[str, ...]]]:
    """Temporarily switch mode, restoring the previous state on exit."""
    global _mode, _cloud_stages
    with _LOCK:
        prev_mode = _mode
        prev_stages = _cloud_stages
    current = set_mode(mode, cloud_stages=cloud_stages)
    try:
        yield current
    finally:
        with _LOCK:
            _mode = prev_mode
            _cloud_stages = prev_stages


def _destination_for(stage: str, mode: str, cloud_stages: Sequence[str]) -> str:
    name = (stage or "").strip().lower()
    if name == "ocr" or mode == MODE_LOCAL_ONLY or name not in tuple(cloud_stages):
        return "local"
    return "cloud"


def stage_destination(stage: str) -> str:
    with _LOCK:
        return _destination_for(stage, _mode, _cloud_stages)


def allows_cloud(stage: str) -> bool:
    return stage_destination(stage) == "cloud"


def local_only_egress_disabled() -> bool:
    """True when the process is in local-only mode (every stage stays on the machine)."""
    return get_mode() == MODE_LOCAL_ONLY


def sanitize_endpoint(endpoint: str) -> str:
    """Strip userinfo, query and fragment from an endpoint URL."""
    if not endpoint or not isinstance(endpoint, str):
        return ""
    try:
        from urllib.parse import urlsplit, urlunsplit

        parts = urlsplit(endpoint.strip())
        host = parts.hostname or ""
        netloc = host
        try:
            port = parts.port
        except ValueError:
            port = None
        if port:
            netloc = f"{host}:{port}"
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except Exception:
        return ""


def require_cloud_allowed(stage: str, endpoint: str = "") -> None:
    if not allows_cloud(stage):
        raise LocalOnlyEgressError(stage, sanitize_endpoint(endpoint))


# ---------------------------------------------------------------------------
# 5. Sensitive-field redaction
# ---------------------------------------------------------------------------

_PLACEHOLDERS: dict[str, str] = {
    "api_key_or_token": "[已脱敏:密钥]",
    "id_card": "[已脱敏:身份证]",
    "bank_card": "[已脱敏:银行卡]",
    "password": "[已脱敏:密码]",
    "verification_code": "[已脱敏:验证码]",
    "email": "[已脱敏:邮箱]",
    "phone_number": "[已脱敏:手机号]",
    "private_address": "[已脱敏:住址]",
}


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int]
    total_redactions: int
    categories: tuple[str, ...]


def _live_env_secrets() -> tuple[str, ...]:
    """Exact live values of provider env vars (len >= 6), longest first."""
    try:
        from core.providers import ENV_VARS  # type: ignore

        names = tuple(ENV_VARS or ())
    except Exception:
        names = ()
    values: set[str] = set()
    for name in names:
        try:
            raw = os.environ.get(str(name), "") or ""
        except Exception:
            raw = ""
        value = raw.strip()
        if len(value) >= 6:
            values.add(value)
    return tuple(sorted(values, key=len, reverse=True))


# Ordered so longer / more specific rules run first.
_RULES: tuple[tuple[str, "re.Pattern[str]"], ...] = (
    (
        "api_key_or_token",
        re.compile(
            r"-----BEGIN [A-Z ]{0,40}PRIVATE KEY-----[\s\S]*?"
            r"-----END [A-Z ]{0,40}PRIVATE KEY-----"
        ),
    ),
    (
        "api_key_or_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{8,}"),
    ),
    (
        "api_key_or_token",
        re.compile(
            r"(?i)\b(?:api_key|access_token|secret_key|private_key)\s*[:=]\s*"
            r"[\"']?[^\s\"',;]{6,}[\"']?"
        ),
    ),
    ("api_key_or_token", re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}")),
    ("api_key_or_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}")),
    ("api_key_or_token", re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}")),
    (
        "password",
        re.compile(
            r"(?i)(?:登录密码|支付密码|交易密码|开机密码|门禁密码|开锁密码|密码|口令|pin码|"
            r"password|passwd|passcode)\s*(?:是|为|[:=：])\s*"
            r"[^\s，,。；;！？!?\"'”’]{3,}"
        ),
    ),
    (
        "verification_code",
        re.compile(
            r"(?i)(?:验证码|校验码|动态码|短信码|口令码|安全码|取件码|核销码|"
            r"(?<![A-Za-z0-9])(?:otp|2fa|totp)|(?<![A-Za-z0-9])verification\s*code)"
            r"\s*(?:是|为|[:=：])?\s*\d{4,8}\b"
        ),
    ),
    (
        "id_card",
        re.compile(
            r"(?<!\d)[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])"
            r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?![\dXx])"
        ),
    ),
    (
        "id_card",
        re.compile(r"(?:身份证|证件号|护照号)\s*[:=：是为]?\s*[A-Za-z0-9]{6,20}"),
    ),
    ("bank_card", re.compile(r"(?<!\d)\d(?:[ \-]?\d){15,18}(?!\d)")),
    (
        "bank_card",
        re.compile(
            r"(?:银行卡|卡号|信用卡|储蓄卡|借记卡)\s*[:=：是为]?\s*\d[\d\s\-]{11,22}\d"
        ),
    ),
    ("bank_card", re.compile(r"(?i)\b(?:cvv|cvc)\b\s*[:=：是为]?\s*\d{3,4}\b")),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "phone_number",
        re.compile(r"(?<!\d)(?:\+86|86-)?1[3-9]\d[\s\-]\d{4}[\s\-]\d{4}(?!\d)"),
    ),
    ("phone_number", re.compile(r"(?<!\d)(?:\+86|86-)?1[3-9]\d{9}(?!\d)")),
    ("phone_number", re.compile(r"(?<!\d)0\d{2,3}-\d{7,8}(?!\d)")),
    (
        "private_address",
        re.compile(
            r"(?:家庭住址|详细住址|收货地址|身份证地址|地址)\s*(?:是|为|[:=：])\s*"
            r"[^\n。；;！？!?]{4,60}"
        ),
    ),
    (
        "private_address",
        re.compile(
            r"[\u4e00-\u9fff]{2,8}(?:路|街|巷|大道)\d{1,4}号"
            r"[\u4e00-\u9fff0-9A-Za-z\-]{1,20}(?:栋|幢|号楼|单元|室)"
        ),
    ),
)


def redact_text(text: str) -> RedactionResult:
    """Redact sensitive substrings; raw secrets never survive in the output."""
    if not isinstance(text, str) or not text:
        return RedactionResult(
            text=text if isinstance(text, str) else "",
            counts={},
            total_redactions=0,
            categories=(),
        )

    out = text
    counts: dict[str, int] = {}
    order: list[str] = []

    def _apply(category: str, pattern: "re.Pattern[str]") -> None:
        nonlocal out
        placeholder = _PLACEHOLDERS[category]
        new_text, hits = pattern.subn(lambda _m, _p=placeholder: _p, out)
        if hits:
            out = new_text
            counts[category] = counts.get(category, 0) + hits
            if category not in order:
                order.append(category)

    secrets = _live_env_secrets()
    if secrets:
        try:
            _apply(
                "api_key_or_token",
                re.compile("|".join(re.escape(value) for value in secrets)),
            )
        except re.error:
            pass

    for category, pattern in _RULES:
        _apply(category, pattern)

    return RedactionResult(
        text=out,
        counts=counts,
        total_redactions=sum(counts.values()),
        categories=tuple(order),
    )


def redact_payload(obj: Any) -> tuple[object, dict]:
    """Recursively redact a payload; returns ``(redacted, summary)``."""
    counts: dict[str, int] = {}
    order: list[str] = []
    total = 0

    def _merge(result: RedactionResult) -> None:
        nonlocal total
        total += result.total_redactions
        for key, value in result.counts.items():
            counts[key] = counts.get(key, 0) + value
        for category in result.categories:
            if category not in order:
                order.append(category)

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            result = redact_text(node)
            _merge(result)
            return result.text
        if isinstance(node, dict):
            return {
                (_walk(key) if isinstance(key, str) else key): _walk(value)
                for key, value in node.items()
            }
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, tuple):
            return tuple(_walk(item) for item in node)
        return node

    redacted = _walk(obj)
    summary = {
        "total_redactions": total,
        "counts": dict(counts),
        "categories": list(order),
    }
    return redacted, summary


# ---------------------------------------------------------------------------
# 6. Outbound manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OutboundManifest:
    timestamp: str
    stage: str
    mode: str
    destination: str
    provider: str
    model: str
    endpoint: str
    fields_included: tuple[str, ...]
    fields_excluded: tuple[str, ...]
    payload_chars: int
    redacted_count: int
    redacted_categories: tuple[str, ...]
    redacted_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "stage": self.stage,
            "mode": self.mode,
            "destination": self.destination,
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "fields_included": list(self.fields_included),
            "fields_excluded": list(self.fields_excluded),
            "payload_chars": int(self.payload_chars),
            "redacted_count": int(self.redacted_count),
            "redacted_categories": list(self.redacted_categories),
            "redacted_counts": dict(self.redacted_counts),
        }

    def format_summary(self) -> str:
        cats = ",".join(self.redacted_categories) or "-"
        fields = ",".join(self.fields_included) or "-"
        return (
            f"[出网清单] {self.timestamp} stage={self.stage} mode={self.mode} "
            f"dest={self.destination} provider={self.provider or '-'} "
            f"model={self.model or '-'} endpoint={self.endpoint or '-'} "
            f"fields={fields} chars={self.payload_chars} "
            f"redacted={self.redacted_count} categories={cats}"
        )


def _as_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    try:
        return tuple(str(item) for item in value)
    except TypeError:
        return ()


def _as_count_dict(value: Any) -> dict[str, int]:
    """Sanitize a redaction-count mapping to ``{str: int}`` only — never raw secrets."""
    if not isinstance(value, dict):
        return {}
    out: dict[str, int] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            continue
        try:
            out[key] = int(item)
        except (TypeError, ValueError, OverflowError):
            continue
    return out


def build_outbound_manifest(
    stage: str,
    *,
    provider: str = "",
    model: str = "",
    endpoint: str = "",
    fields_included: Any = None,
    fields_excluded: Any = None,
    payload_chars: int = 0,
    redaction_summary: dict | None = None,
    redacted_counts: dict | None = None,
    mode: str | None = None,
) -> OutboundManifest:
    stage_name = (stage or "").strip().lower()
    with _LOCK:
        effective_mode = normalize_mode(mode) if mode is not None else _mode
        destination = _destination_for(stage_name, effective_mode, _cloud_stages)

    inventory = STAGE_INVENTORY.get(stage_name, {}) or {}
    if fields_included is None:
        fields_included = inventory.get("outbound_fields")
    if fields_excluded is None:
        fields_excluded = inventory.get("excluded_fields")

    summary = redaction_summary or {}
    try:
        redacted_count = int(summary.get("total_redactions", 0) or 0)
    except (TypeError, ValueError):
        redacted_count = 0

    counts = redacted_counts if redacted_counts is not None else summary.get("counts")

    return OutboundManifest(
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        stage=stage_name,
        mode=effective_mode,
        destination=destination,
        provider=str(provider or ""),
        model=str(model or ""),
        endpoint=sanitize_endpoint(endpoint),
        fields_included=_as_str_tuple(fields_included),
        fields_excluded=_as_str_tuple(fields_excluded),
        payload_chars=int(payload_chars or 0),
        redacted_count=redacted_count,
        redacted_categories=_as_str_tuple(summary.get("categories")),
        redacted_counts=_as_count_dict(counts),
    )


def record_manifest(manifest: OutboundManifest) -> OutboundManifest:
    with _LOCK:
        _manifests.append(manifest)
    return manifest


def recent_manifests(limit: int = 20, *, stage: str | None = None) -> list[dict]:
    wanted = (stage or "").strip().lower() if stage else None
    with _LOCK:
        items = list(_manifests)
    if wanted:
        items = [item for item in items if item.stage == wanted]
    items.reverse()
    try:
        count = int(limit)
    except (TypeError, ValueError):
        count = 20
    if count < 0:
        count = 0
    return [item.to_dict() for item in items[:count]]


def clear_manifests() -> None:
    with _LOCK:
        _manifests.clear()


# ---------------------------------------------------------------------------
# 7. Local small-model / heuristic helpers
# ---------------------------------------------------------------------------

_TEXT_KEYS = ("text", "content", "message", "body", "msg")
_ID_KEYS = ("id", "msg_id", "message_id", "uid", "key")


def _message_text(message: Any) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, dict):
        for key in _TEXT_KEYS:
            value = message.get(key)
            if isinstance(value, str):
                return value
    return ""


def _message_id(message: Any, index: int) -> Any:
    if isinstance(message, dict):
        for key in _ID_KEYS:
            if message.get(key) is not None:
                return message.get(key)
    return index


def _resolve_target(messages: Any, reply_to: Any = None) -> Any:
    if reply_to is not None:
        return reply_to
    try:
        items = list(messages or [])
    except TypeError:
        return ""
    for message in reversed(items):
        if isinstance(message, dict):
            for key in _ID_KEYS:
                value = message.get(key)
                if value is not None:
                    return value
    return ""


_SCENE_ANSWERS: dict[str, dict[str, Any]] = {
    "risk": {
        "literal_question": {"type": "noul", "noul": 0.1},
        "is_banter": {"type": "noul", "noul": 0.0},
        "true_intent": {"type": "choice", "choice": "vent_anger"},
        "danger_level": {"type": "score", "score": 7.0},
        "should_reply_now": {"type": "noul", "noul": 0.8},
        "best_action": {"type": "choice", "choice": "acknowledge"},
        "she_needs": {"type": "choice", "choice": "care"},
        "tension_resolved": {"type": "noul", "noul": 0.0},
    },
    "conflict": {
        "literal_question": {"type": "noul", "noul": 0.1},
        "is_banter": {"type": "noul", "noul": 0.0},
        "true_intent": {"type": "choice", "choice": "vent_anger"},
        "danger_level": {"type": "score", "score": 6.0},
        "should_reply_now": {"type": "noul", "noul": 0.7},
        "best_action": {"type": "choice", "choice": "acknowledge"},
        "she_needs": {"type": "choice", "choice": "care"},
        "tension_resolved": {"type": "noul", "noul": 0.0},
    },
    "boundary": {
        "literal_question": {"type": "noul", "noul": 0.2},
        "is_banter": {"type": "noul", "noul": 0.0},
        "true_intent": {"type": "choice", "choice": "request_action"},
        "danger_level": {"type": "score", "score": 5.0},
        "should_reply_now": {"type": "noul", "noul": 0.7},
        "best_action": {"type": "choice", "choice": "push_back"},
        "she_needs": {"type": "choice", "choice": "nothing"},
        "tension_resolved": {"type": "noul", "noul": 0.1},
    },
    "space": {
        "literal_question": {"type": "noul", "noul": 0.3},
        "is_banter": {"type": "noul", "noul": 0.0},
        "true_intent": {"type": "choice", "choice": "close_topic"},
        "danger_level": {"type": "score", "score": 4.0},
        "should_reply_now": {"type": "noul", "noul": 0.1},
        "best_action": {"type": "choice", "choice": "say_less"},
        "she_needs": {"type": "choice", "choice": "nothing"},
        "tension_resolved": {"type": "noul", "noul": 0.2},
    },
    "listen": {
        "literal_question": {"type": "noul", "noul": 0.2},
        "is_banter": {"type": "noul", "noul": 0.0},
        "true_intent": {"type": "choice", "choice": "vent_anger"},
        "danger_level": {"type": "score", "score": 3.0},
        "should_reply_now": {"type": "noul", "noul": 0.6},
        "best_action": {"type": "choice", "choice": "acknowledge"},
        "she_needs": {"type": "choice", "choice": "care"},
        "tension_resolved": {"type": "noul", "noul": 0.1},
    },
    "vent": {
        "literal_question": {"type": "noul", "noul": 0.2},
        "is_banter": {"type": "noul", "noul": 0.0},
        "true_intent": {"type": "choice", "choice": "vent_anger"},
        "danger_level": {"type": "score", "score": 3.0},
        "should_reply_now": {"type": "noul", "noul": 0.6},
        "best_action": {"type": "choice", "choice": "acknowledge"},
        "she_needs": {"type": "choice", "choice": "care"},
        "tension_resolved": {"type": "noul", "noul": 0.1},
    },
    "work": {
        "literal_question": {"type": "noul", "noul": 0.9},
        "is_banter": {"type": "noul", "noul": 0.0},
        "true_intent": {"type": "choice", "choice": "request_action"},
        "danger_level": {"type": "score", "score": 1.0},
        "should_reply_now": {"type": "noul", "noul": 0.9},
        "best_action": {"type": "choice", "choice": "explain"},
        "she_needs": {"type": "choice", "choice": "action"},
        "tension_resolved": {"type": "noul", "noul": 0.9},
    },
    "invite": {
        "literal_question": {"type": "noul", "noul": 0.9},
        "is_banter": {"type": "noul", "noul": 0.1},
        "true_intent": {"type": "choice", "choice": "request_action"},
        "danger_level": {"type": "score", "score": 1.0},
        "should_reply_now": {"type": "noul", "noul": 0.9},
        "best_action": {"type": "choice", "choice": "make_plan"},
        "she_needs": {"type": "choice", "choice": "action"},
        "tension_resolved": {"type": "noul", "noul": 0.9},
    },
    "close": {
        "literal_question": {"type": "noul", "noul": 0.8},
        "is_banter": {"type": "noul", "noul": 0.0},
        "true_intent": {"type": "choice", "choice": "close_topic"},
        "danger_level": {"type": "score", "score": 0.0},
        "should_reply_now": {"type": "noul", "noul": 0.2},
        "best_action": {"type": "choice", "choice": "say_less"},
        "she_needs": {"type": "choice", "choice": "nothing"},
        "tension_resolved": {"type": "noul", "noul": 0.9},
    },
    "thanks": {
        "literal_question": {"type": "noul", "noul": 0.8},
        "is_banter": {"type": "noul", "noul": 0.0},
        "true_intent": {"type": "choice", "choice": "close_topic"},
        "danger_level": {"type": "score", "score": 0.0},
        "should_reply_now": {"type": "noul", "noul": 0.3},
        "best_action": {"type": "choice", "choice": "acknowledge"},
        "she_needs": {"type": "choice", "choice": "nothing"},
        "tension_resolved": {"type": "noul", "noul": 0.9},
    },
    "banter": {
        "literal_question": {"type": "noul", "noul": 0.1},
        "is_banter": {"type": "noul", "noul": 0.9},
        "true_intent": {"type": "choice", "choice": "casual_chat"},
        "danger_level": {"type": "score", "score": 0.0},
        "should_reply_now": {"type": "noul", "noul": 0.7},
        "best_action": {"type": "choice", "choice": "play_along"},
        "she_needs": {"type": "choice", "choice": "play"},
        "tension_resolved": {"type": "noul", "noul": 0.9},
    },
    "news": {
        "literal_question": {"type": "noul", "noul": 0.8},
        "is_banter": {"type": "noul", "noul": 0.1},
        "true_intent": {"type": "choice", "choice": "casual_chat"},
        "danger_level": {"type": "score", "score": 0.0},
        "should_reply_now": {"type": "noul", "noul": 0.6},
        "best_action": {"type": "choice", "choice": "acknowledge"},
        "she_needs": {"type": "choice", "choice": "care"},
        "tension_resolved": {"type": "noul", "noul": 0.9},
    },
    "share": {
        "literal_question": {"type": "noul", "noul": 0.8},
        "is_banter": {"type": "noul", "noul": 0.1},
        "true_intent": {"type": "choice", "choice": "casual_chat"},
        "danger_level": {"type": "score", "score": 0.0},
        "should_reply_now": {"type": "noul", "noul": 0.6},
        "best_action": {"type": "choice", "choice": "acknowledge"},
        "she_needs": {"type": "choice", "choice": "care"},
        "tension_resolved": {"type": "noul", "noul": 0.9},
    },
    "casual": {
        "literal_question": {"type": "noul", "noul": 0.8},
        "is_banter": {"type": "noul", "noul": 0.1},
        "true_intent": {"type": "choice", "choice": "casual_chat"},
        "danger_level": {"type": "score", "score": 0.0},
        "should_reply_now": {"type": "noul", "noul": 0.5},
        "best_action": {"type": "choice", "choice": "acknowledge"},
        "she_needs": {"type": "choice", "choice": "nothing"},
        "tension_resolved": {"type": "noul", "noul": 0.9},
    },
}


def local_classify_intent(
    messages: Any,
    context_note: str = "",
    keep: int = 20,
    reply_to: Any = None,
) -> dict:
    """Local heuristic intent classification (no network)."""
    scene = "casual"
    try:
        from core.guard import context  # type: ignore
        from core.tone import scene as tone_scene  # type: ignore

        ctx = context(messages, reply_to, keep)
        label = tone_scene(messages, reply_to, keep, ctx)
        if isinstance(label, str) and label in _SCENE_ANSWERS:
            scene = label
    except Exception:
        scene = "casual"

    answers = {k: dict(v) for k, v in _SCENE_ANSWERS[scene].items()}
    return {
        "answers": answers,
        "usage": {"mode": MODE_LOCAL_ONLY, "engine": "local_heuristic"},
        "scene": scene,
        "source": "local",
        "context_note": context_note,
        "reply_to": reply_to,
    }


_COMMIT_HINTS = (
    "明天", "今晚", "今天", "后天", "周末", "周一", "周二", "周三", "周四", "周五",
    "周六", "周日", "下周", "点", "约", "见面", "帮你", "我会", "给你", "发你",
    "记得", "别忘", "改天", "下次", "一起", "等你", "到时", "准时", "安排", "答应",
)
_FACT_HINTS = (
    "我是", "我在", "我喜欢", "我不喜欢", "我住在", "我上班", "我的", "生日",
    "工作", "学校", "公司", "家里", "喜欢", "讨厌", "习惯", "最近", "工资",
)


def local_summarize_messages(
    previous_summary: str,
    messages: list[dict],
    *,
    max_chars: int = 1200,
) -> str:
    """Extractive local summary: keeps old lines, adds new [约定]/[事实] lines."""
    old_lines: list[str] = []
    for raw_line in (previous_summary or "").splitlines():
        line = raw_line.strip()
        if line:
            old_lines.append(redact_text(line).text)

    new_lines: list[str] = []
    try:
        items = list(messages or [])
    except TypeError:
        items = []
    for message in items:
        text = _message_text(message)
        if not text:
            continue
        for piece in re.split(r"[\n。！？!?；;]+", text):
            piece = piece.strip(" \t　，,、")
            if len(piece) < 4 or len(piece) > 60:
                continue
            if any(hint in piece for hint in _COMMIT_HINTS):
                prefix = "[约定]"
            elif any(hint in piece for hint in _FACT_HINTS):
                prefix = "[事实]"
            else:
                continue
            new_lines.append(f"{prefix}{redact_text(piece).text}")

    lines: list[str] = []
    seen: set[str] = set()
    for line in old_lines + new_lines:
        if line in seen:
            continue
        seen.add(line)
        lines.append(line)

    try:
        limit = int(max_chars)
    except (TypeError, ValueError):
        limit = 1200
    if limit <= 0:
        return ""

    def _size(items: list[str]) -> int:
        return sum(len(item) + 1 for item in items)

    while len(lines) > 1 and _size(lines) > limit:
        lines.pop(0)

    out = "\n".join(lines)
    if len(out) > limit:
        out = out[:limit]
    return out


_NOISE_FRAGMENT = re.compile(r"^\d{1,4}[\u4e00-\u9fff]{1,2}$")


def local_proofread_messages(messages: list[dict], *, force: bool = False) -> dict:
    """Whitespace cleanup plus deletion of short numeric+Chinese noise fragments."""
    try:
        items = list(messages or [])
    except TypeError:
        items = []

    checked = len(items)
    changed = 0
    deleted = 0
    corrections: list[dict] = []
    deleted_ids: list[Any] = []
    last_index = len(items) - 1

    for index, message in enumerate(items):
        message_id = _message_id(message, index)
        text = _message_text(message)
        if not text:
            continue

        cleaned = re.sub(r"[ \t　]+", " ", text)
        cleaned = "\n".join(part.strip() for part in cleaned.splitlines())
        cleaned = cleaned.strip()

        is_last = index == last_index
        if (not cleaned or _NOISE_FRAGMENT.match(cleaned)) and (force or not is_last):
            deleted += 1
            deleted_ids.append(message_id)
            corrections.append(
                {
                    "id": message_id,
                    "before": text,
                    "after": "",
                    "reason": "noise_fragment" if cleaned else "empty",
                }
            )
            continue

        if cleaned != text:
            changed += 1
            corrections.append(
                {"id": message_id, "before": text, "after": cleaned, "reason": "whitespace"}
            )

    return {
        "checked": checked,
        "changed": changed,
        "deleted": deleted,
        "corrections": corrections,
        "deleted_ids": deleted_ids,
        "source": "local",
    }


def local_draft_replies(
    messages: Any,
    persona: str = "",
    *,
    target: Any = None,
    keep: int = 20,
) -> dict:
    """Local-only reply drafting built on ``core.fast.finish``."""
    try:
        from core.fast import finish  # type: ignore

        result = finish(messages, target, raw="", keep=keep)
        if not isinstance(result, dict):
            result = {"candidates": [], "levels": [], "best_index": 0}
    except Exception:
        result = {
            "candidates": [],
            "levels": [],
            "best_index": 0,
            "best_reply": "",
            "reply_to": target,
            "local": [],
            "answers": {},
            "usage": {},
            "rejected": {},
        }

    result.setdefault("candidates", [])
    result.setdefault("levels", [])
    result.setdefault("best_index", 0)
    result.setdefault("local", [])
    result.setdefault("answers", {})
    result.setdefault("usage", {})
    result.setdefault("rejected", {})
    result["persona"] = persona
    result["source"] = "local_only"
    result["engine"] = "local_template_guard"
    result["data_boundary"] = {
        "mode": get_mode(),
        "destination": "local",
        "egress": False,
    }
    return result


def local_retrieve_messages(
    store: Any,
    chat: str,
    query_texts: Any,
    *,
    exclude_ids: Any = (),
    top_k: int = 4,
) -> list[dict]:
    """Local retrieval wrapper around ``store.retrieve``."""
    if store is None or not hasattr(store, "retrieve"):
        return []

    if isinstance(query_texts, str):
        queries: Any = [query_texts]
    elif query_texts is None:
        queries = []
    else:
        queries = list(query_texts)

    excluded = list(exclude_ids or ())

    attempts = (
        lambda: store.retrieve(chat, queries, exclude_ids=excluded, top_k=top_k),
        lambda: store.retrieve(chat, queries, exclude_ids=excluded, limit=top_k),
        lambda: store.retrieve(chat, queries, excluded, top_k),
        lambda: store.retrieve(chat, queries),
    )
    for attempt in attempts:
        try:
            found = attempt()
        except TypeError:
            continue
        except Exception:
            return []
        if found is None:
            return []
        try:
            return [item for item in found]
        except TypeError:
            return []
    return []


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    assert normalize_mode(None) == MODE_HYBRID
    assert normalize_mode("  HYBRID ") == MODE_HYBRID
    assert normalize_mode("bogus") == MODE_LOCAL_ONLY
    assert normalize_cloud_stages(None) == CLOUD_ELIGIBLE_STAGES
    assert normalize_cloud_stages(["ocr", "drafting", "drafting", "nope"]) == ("drafting",)
    assert set(STAGE_INVENTORY) == set(PIPELINE_STAGES)

    sample = (
        "密钥 sk-abcdefghijklmnop 手机号 13800138000 "
        "八点地铁口 10:30 6块 明天见 S U"
    )
    redacted = redact_text(sample)
    assert "sk-abcdefghijklmnop" not in redacted.text
    assert "13800138000" not in redacted.text
    for safe in ("八点地铁口", "10:30", "6块", "明天见"):
        assert safe in redacted.text, safe
    assert redact_text("S U").total_redactions == 0

    payload, summary = redact_payload({"a": "密码是hunter2", "b": ["x@y.com"]})
    assert summary["total_redactions"] >= 2
    assert "hunter2" not in str(payload)

    with mode_scope(MODE_LOCAL_ONLY):
        assert stage_destination("intent") == "local"
        try:
            require_cloud_allowed("intent", "https://u:p@api.example.com/v1?x=1#f")
        except LocalOnlyEgressError as exc:
            assert exc.stage == "intent"
            assert exc.endpoint == "https://api.example.com/v1"
        else:
            raise AssertionError("expected LocalOnlyEgressError")
    assert stage_destination("ocr") == "local"

    manifest = build_outbound_manifest(
        "intent",
        provider="p",
        model="m",
        endpoint="https://u:p@api.example.com/v1?x=1",
        fields_included=["recent_messages"],
        payload_chars=10,
        redaction_summary=summary,
    )
    record_manifest(manifest)
    assert recent_manifests(1)
    assert manifest.format_summary()

    print("data_boundary ok")
