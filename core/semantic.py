# -*- coding: utf-8 -*-
"""语义检索：OpenRouter embeddings + 关键词混合排序。

不引入本地向量库：消息向量按会话缓存在 data/embeddings/<sha1(chat)[:20]>.json；
首次查某会话时补缺失的向量，之后只嵌入新消息和当前 query。embedding 失败由调用方
回退到纯关键词检索，记忆功能本身不因网络/配额失败而不可用。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request

try:
    from . import memory_layers
    from . import data_boundary
    from .jev_client import _api_key, redact_secrets
    from .memory import RETRIEVAL_TOP_K, _same_msg, _terms
    from .providers import LLM_ENV, OPENROUTER_BASE
except ImportError:  # 直接脚本运行
    import memory_layers
    import data_boundary
    from jev_client import _api_key, redact_secrets
    from memory import RETRIEVAL_TOP_K, _same_msg, _terms
    from providers import LLM_ENV, OPENROUTER_BASE

DEFAULT_EMBEDDING_MODEL = "baai/bge-m3"
EMBED_BATCH = 32
SEMANTIC_WEIGHT = 0.65
KEYWORD_WEIGHT = 0.35
MIN_QUERY_CHARS = 4
DEFAULT_MIN_SIM = 0.65
# bge-m3 / qwen3 的相似度刻度不一样；按模型给一个保守下限，低于下限且没有关键词命中的不投。
MODEL_MIN_SIM = {
    "baai/bge-m3": 0.67,
    "qwen/qwen3-embedding-4b": 0.60,
    "qwen/qwen3-embedding-8b": 0.60,
    "cohere/embed-5-fast": 0.78,
    "cohere/embed-5-pro": 0.78,
    "openai/text-embedding-3-small": 0.55,
    "openai/text-embedding-3-large": 0.55,
}
_QUERY_CACHE: dict[tuple[str, str, str], list[float]] = {}


class SemanticError(Exception):
    """embedding 请求/解析失败；调用方会退回关键词检索。"""


def _endpoint(provider: str, base_url: str | None) -> tuple[str, str]:
    """返回 (base_url, api_key)。语义检索固定走 OpenRouter embeddings。

    当前起草来源是 OpenRouter 时复用 LLM_API_KEY 与自定义 Base URL；
    其它起草来源则优先读 OPENROUTER_API_KEY，没有就抛错走关键词回退。
    """
    if provider == "openrouter":
        base = (base_url or OPENROUTER_BASE).rstrip("/")
        key = _api_key(LLM_ENV)
    else:
        base = OPENROUTER_BASE.rstrip("/")
        key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
        if not key:
            raise SemanticError("语义检索需要 OpenRouter 的 key（当前起草来源不是 OpenRouter）")
    return base, key


def _embed_batch(texts: list[str], *, model: str, base: str, key: str,
                 timeout: float = 30.0) -> list[list[float]]:
    data_boundary.require_cloud_allowed("retrieval", endpoint=base)
    body = json.dumps({"model": model, "input": texts}, ensure_ascii=False).encode("utf-8")
    last = ""
    for attempt in range(4):
        req = urllib.request.Request(
            base + "/embeddings", data=body, method="POST",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     "User-Agent": "jev-chat-windows"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data") if isinstance(data, dict) else None
            if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
                raise SemanticError("embedding 返回格式不对")
            if len(items) != len(texts):
                raise SemanticError("embedding 返回数量/维度不对")
            # 全部省略 index 时沿用返回顺序；否则必须与本批输入一一对应，避免缓存错位。
            if any("index" in item for item in items):
                indices = [item.get("index") for item in items]
                if any(type(i) is not int for i in indices) or set(indices) != set(range(len(texts))):
                    raise SemanticError("embedding 返回索引与输入不匹配")
                items.sort(key=lambda item: item["index"])
            vecs = []
            for item in items:
                values = item.get("embedding")
                if not isinstance(values, list) or not values or any(type(v) not in (float, int) for v in values):
                    raise SemanticError("embedding 必须是非空数字数组")
                try:
                    vec = [float(v) for v in values]
                except OverflowError:
                    raise SemanticError("embedding 数值超出范围") from None
                if not all(math.isfinite(v) for v in vec):
                    raise SemanticError("embedding 含非有限数值")
                vecs.append(vec)
            if not vecs:
                return []
            dim = len(vecs[0])
            if any(len(v) != dim for v in vecs):
                raise SemanticError("embedding 维度不一致")
            return vecs
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code in (429, 500, 502, 503, 504, 529) and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            detail = ""
            try:
                detail = redact_secrets(exc.read().decode("utf-8", errors="replace"))[:200]
            except Exception:
                pass
            raise SemanticError(f"embedding {last}: {detail or '请求失败'}") from None
        except (TimeoutError, OSError, ValueError) as exc:
            last = redact_secrets(str(exc))[:160]
            if attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise SemanticError(f"embedding 请求失败: {last}") from None
    raise SemanticError(f"embedding {last or '请求失败'}")


def embed_texts(texts, *, model: str = DEFAULT_EMBEDDING_MODEL,
                provider: str = "openrouter", base_url: str | None = None,
                timeout: float = 30.0) -> list[list[float]]:
    """批量 embedding；超过 EMBED_BATCH 自动分批。失败抛 SemanticError。"""
    data_boundary.require_cloud_allowed("retrieval", endpoint=base_url or OPENROUTER_BASE)
    items = [str(t or "") for t in (texts or [])]
    if not items:
        return []
    base, key = _endpoint(provider, base_url)
    redacted_items, summary = data_boundary.redact_payload(items)
    items = [str(x or "") for x in redacted_items]
    data_boundary.record_manifest(data_boundary.build_outbound_manifest(
        "retrieval",
        provider=provider,
        model=model,
        endpoint=base,
        payload_chars=sum(len(x) for x in items),
        redaction_summary=summary,
    ))
    out: list[list[float]] = []
    for i in range(0, len(items), EMBED_BATCH):
        out.extend(_embed_batch(items[i:i + EMBED_BATCH], model=model, base=base, key=key,
                                timeout=timeout))
    return out


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _text_hash(text: str) -> str:
    return hashlib.sha1(_norm_text(text).encode("utf-8")).hexdigest()[:16]


def _cache_key(m: dict) -> str:
    return f"{int(m.get('id') or 0)}:{_text_hash(m.get('text', ''))}"


def _cache_path(store, chat: str) -> str:
    # store.root 是 data/archive；向量放 data/embeddings，避免被 list_chats 当存档读
    return os.path.join(os.path.dirname(store.root), "embeddings",
                        hashlib.sha1(chat.encode("utf-8")).hexdigest()[:20] + ".json")


def clear_cache(store, chat=None):
    with store.write_lock:
        if chat is None:
            root = os.path.join(os.path.dirname(store.root), "embeddings")
            filenames = [os.path.join(root, name) for name in os.listdir(root)
                         if re.fullmatch(r"[0-9a-f]{20}\.json(?:\.tmp)?", name)] if os.path.isdir(root) else []
        else:
            path = _cache_path(store, chat)
            filenames = (path, path + ".tmp")
        for filename in filenames:
            try:
                os.remove(filename)
            except FileNotFoundError:
                pass
        for key in list(_QUERY_CACHE):
            if chat is None or key[0] == chat:
                _QUERY_CACHE.pop(key, None)


def _load_cache(store, chat: str, model: str) -> dict:
    try:
        from .local_store import read_json
    except ImportError:
        from local_store import read_json
    path = _cache_path(store, chat)
    try:
        data = read_json(path)
        if isinstance(data, dict) and data.get("model") == model and isinstance(data.get("vectors"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"model": model, "dim": 0, "vectors": {}}


def _save_cache(store, chat: str, data: dict, keys: set[str]) -> None:
    try:
        from .local_store import write_json
    except ImportError:
        from local_store import write_json
    vectors = {k: v for k, v in (data.get("vectors") or {}).items() if k in keys}
    data["vectors"] = vectors
    path = _cache_path(store, chat)
    try:
        write_json(path, data)
    except (OSError, ValueError):
        pass  # 缓存写失败或加密库未解锁时不影响本次检索，且绝不降级写明文


def _call_embedder(texts: list[str], *, model: str, provider: str,
                   base_url: str | None, timeout: float, embed_fn=None) -> list[list[float]]:
    if embed_fn is not None:
        return [list(v) for v in embed_fn(texts)]
    return embed_texts(texts, model=model, provider=provider, base_url=base_url, timeout=timeout)


def _ensure_vectors(store, chat: str, msgs: list[dict], query: str | None, *, revision,
                    model: str, provider: str, base_url: str | None,
                    timeout: float, embed_fn=None) -> tuple[list[float] | None, dict[int, list[float]]]:
    """补齐消息/查询向量；返回 (query_vec, {message_id: vector})。"""
    cache = _load_cache(store, chat, model)
    vectors: dict[str, list[float]] = cache.get("vectors") or {}
    key_of: dict[int, str] = {}
    missing_texts: list[str] = []
    missing_keys: list[str] = []
    for m in msgs:
        text = _norm_text(m.get("text", ""))
        if len(text) < 2:
            continue
        key = _cache_key(m)
        key_of[int(m.get("id") or 0)] = key
        if key not in vectors:
            missing_keys.append(key)
            missing_texts.append(text[:1200])

    qnorm = _norm_text(query or "")
    qkey = (chat, model, qnorm)
    qvec = _QUERY_CACHE.get(qkey) if qnorm else None
    need_query = bool(qnorm) and qvec is None
    texts = ([qnorm[:1200]] if need_query else []) + missing_texts
    if texts:
        got = _call_embedder(texts, model=model, provider=provider, base_url=base_url,
                             timeout=timeout, embed_fn=embed_fn)
        if len(got) != len(texts):
            raise SemanticError("embedding 返回数量不对")
        off = 0
        with store.write_lock:
            if revision != store.summary_revision(chat):
                return None, {}
            if need_query:
                qvec = got[0]
                _QUERY_CACHE[qkey] = qvec
                if len(_QUERY_CACHE) > 64:
                    _QUERY_CACHE.pop(next(iter(_QUERY_CACHE)))
                off = 1
            for key, vec in zip(missing_keys, got[off:]):
                vectors[key] = vec
            cache["dim"] = len(got[0])
            _save_cache(store, chat, {"model": model, "dim": cache["dim"], "vectors": vectors},
                        set(key_of.values()))
    return qvec, {mid: vectors[k] for mid, k in key_of.items() if k in vectors}


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = math.fsum(x * y for x, y in zip(a, b))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def cached_vectors(store, chat: str, model: str | None = None) -> tuple[dict[int, list[float]], float]:
    """只读返回当前会话已缓存的消息向量及模型阈值，绝不触发网络或模型调用。"""
    model = model or DEFAULT_EMBEDDING_MODEL
    floor = MODEL_MIN_SIM.get(model, DEFAULT_MIN_SIM)
    data = store.load(chat)
    msgs = data.get("messages", [])
    if not msgs:
        return {}, floor
    vectors = _load_cache(store, chat, model).get("vectors") or {}
    if not vectors:
        return {}, floor
    out: dict[int, list[float]] = {}
    for m in msgs:
        key = _cache_key(m)
        if key in vectors:
            out[int(m.get("id") or 0)] = vectors[key]
    return out, floor


def hybrid_retrieve(store, chat: str, query_texts, *, exclude_ids=(),
                    top_k: int = RETRIEVAL_TOP_K, provider: str = "openrouter",
                    model: str | None = None, base_url: str | None = None,
                    timeout: float = 30.0, min_sim: float | None = None,
                    embed_fn=None) -> list[dict]:
    """语义 + 关键词混合检索；embedding 失败直接抛 SemanticError，由调用方回退关键词。"""
    if top_k <= 0:
        return []
    exclude = {int(x) for x in (exclude_ids or []) if str(x).lstrip("-").isdigit()}
    # 本地模式下没有自带 embedder 就绝不出网，直接走关键词检索。
    if embed_fn is None and not data_boundary.allows_cloud("retrieval"):
        return store.retrieve(chat, query_texts, exclude_ids=exclude, top_k=top_k)
    model = model or DEFAULT_EMBEDDING_MODEL
    revision = store.summary_revision(chat)
    data = store.load(chat)
    msgs = data.get("messages", [])
    query = " ".join(str(t or "") for t in (query_texts or [])).strip()
    qnorm = _norm_text(query)
    if not msgs or not qnorm:
        return []
    # 太短的 query（「好的」「啊」）不做语义扩展，避免把无关旧消息拉进来；关键词仍可命中。
    if len(re.sub(r"\s+", "", qnorm)) < MIN_QUERY_CHARS:
        return store.retrieve(chat, query_texts, exclude_ids=exclude, top_k=top_k)
    kw = store.keyword_scores(chat, query_texts, exclude_ids=exclude)
    qvec, vectors = _ensure_vectors(store, chat, msgs, qnorm, revision=revision, model=model,
                                    provider=provider, base_url=base_url, timeout=timeout,
                                    embed_fn=embed_fn)
    if not qvec:
        return store.retrieve(chat, query_texts, exclude_ids=exclude, top_k=top_k)
    floor = min_sim if min_sim is not None else MODEL_MIN_SIM.get(model, DEFAULT_MIN_SIM)
    kw_max = max(kw.values(), default=0.0)
    scored: list[tuple[float, int, dict]] = []
    for pos, m in enumerate(msgs):
        mid = int(m.get("id") or 0)
        if mid in exclude or len(str(m.get("text") or "").strip()) < 2:
            continue
        vec = vectors.get(mid)
        sem = _cosine(qvec, vec) if vec else 0.0
        raw_kw = kw.get(mid, 0.0)
        if sem < floor and raw_kw <= 0:
            continue
        kw_norm = raw_kw / kw_max if kw_max > 0 else 0.0
        scored.append((SEMANTIC_WEIGHT * sem + KEYWORD_WEIGHT * kw_norm, pos, m))
    blocked = (memory_layers.excluded_hit_ids(
        data, [m for _, _, m in scored], terms=_terms, vectors=vectors, min_sim=floor)
        if scored else set())
    scored.sort(key=lambda item: (-item[0], -item[1]))
    chosen: list[tuple[int, dict]] = []
    for _score, pos, m in scored:
        if int(m.get("id") or 0) in blocked or any(_same_msg(m, c) for _p, c in chosen):
            continue
        chosen.append((pos, m))
        if len(chosen) >= top_k:
            break
    return [m for _pos, m in sorted(chosen, key=lambda pair: pair[0])]


def warm_cache(store, chat: str, *, provider: str = "openrouter",
               model: str | None = None, base_url: str | None = None,
               timeout: float = 60.0, embed_fn=None) -> dict:
    """后台预热：把当前存档里缺失的消息向量一次补齐（不查 query）。失败抛 SemanticError。"""
    model = model or DEFAULT_EMBEDDING_MODEL
    # 本地模式下没有自带 embedder 就绝不出网，直接报跳过。
    if embed_fn is None and not data_boundary.allows_cloud("retrieval"):
        return {"embedded": 0,
                "total": len(_load_cache(store, chat, model).get("vectors") or {}),
                "skipped": "local_only"}
    revision = store.summary_revision(chat)
    msgs = store.load(chat).get("messages", [])
    before = len(_load_cache(store, chat, model).get("vectors") or {})
    _ensure_vectors(store, chat, msgs, None, revision=revision, model=model, provider=provider,
                    base_url=base_url, timeout=timeout, embed_fn=embed_fn)
    after = len(_load_cache(store, chat, model).get("vectors") or {})
    return {"embedded": max(0, after - before), "total": after}


if __name__ == "__main__":
    # 不联网：用假 embedding 验证混合排序、阈值、短 query 跳过、缓存复用。
    import tempfile

    from core.memory import MemoryStore

    calls = {"n": 0}

    def fake_embed(texts):
        calls["n"] += 1
        out = []
        for t in texts:
            if any(k in t for k in ("医院", "值班", "调休", "地方")):
                out.append([1.0, 0.0, 0.0, 0.0])
            elif any(k in t for k in ("论文", "毕业")):
                out.append([0.0, 1.0, 0.0, 0.0])
            elif any(k in t for k in ("猫", "宠物")):
                out.append([0.0, 0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 0.0, 1.0])
        return out

    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(td)
        store.append("群S", [("her", "周末去医院值班"), ("me", "论文写得怎么样了"),
                             ("her", "我家猫今天很可爱"), ("me", "好的")])
        # 查询不含「值班/医院」关键词，但语义向量指向医院 → 应召回值班消息
        hits = hybrid_retrieve(store, "群S", ["上次说的那个地方"], top_k=2,
                               model="fake-model", min_sim=0.6, embed_fn=fake_embed)
        assert [m["text"] for m in hits] == ["周末去医院值班"], hits
        n1 = calls["n"]
        # 同一 query + 已缓存消息：不应再请求 embedding
        hits2 = hybrid_retrieve(store, "群S", ["上次说的那个地方"], top_k=2,
                                model="fake-model", min_sim=0.6, embed_fn=fake_embed)
        assert [m["text"] for m in hits2] == ["周末去医院值班"] and calls["n"] == n1
        # 关键词命中仍保留
        hits3 = hybrid_retrieve(store, "群S", ["论文"], top_k=2,
                                model="fake-model", min_sim=0.6, embed_fn=fake_embed)
        assert any("论文" in m["text"] for m in hits3), hits3
        # 短 query 不做语义扩展
        n2 = calls["n"]
        assert hybrid_retrieve(store, "群S", ["嗯嗯"], top_k=2, model="fake-model",
                               min_sim=0.6, embed_fn=fake_embed) == []
        assert calls["n"] == n2
        # 缓存文件已生成，预热第二次不再 embed
        assert os.path.exists(_cache_path(store, "群S"))
        r = warm_cache(store, "群S", model="fake-model", embed_fn=fake_embed)
        assert r["embedded"] == 0 and r["total"] == 4, r
    print("semantic ok")
