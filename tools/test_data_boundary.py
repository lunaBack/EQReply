# -*- coding: utf-8 -*-
"""Offline regression suite for the local-first data boundary.

Discovered automatically by ``python -m tools.regression``.

Guarantees under test:

* the six-stage inventory documents what may leave the machine;
* ``inference_mode`` / ``cloud_stages`` persist and fail closed;
* all eight sensitive categories are redacted with zero raw secrets surviving and zero
  false positives on ordinary chat;
* ``local_only`` produces **zero** outbound cloud calls across the whole pipeline
  (including fallback paths and after a simulated cold restart);
* the hybrid path records sanitized outbound manifests and dispatches only redacted
  payloads.

Everything here is fictional and offline: fake SDK modules are injected into
``sys.modules`` via ``patch.dict`` so the OpenAI / Anthropic / Gemini / TypeSafe /
OpenRouter-urllib / embeddings paths are all exercised without optional packages, and
``socket.socket.connect`` is replaced by a guard that fails hard.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import queue
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
from unittest.mock import Mock, patch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import data_boundary, engine, fast, guard, jev_client, llm, questions, semantic
from core import memory as memory_core
from core import runtime
from app import settings as app_settings
from app import update as app_update


# ---------------------------------------------------------------------------
# ``main`` import helper
#
# ``main`` pulls in the desktop GUI shell (``app.overlay`` -> PySide6 /
# qfluentwidgets) and the capture stack.  When those optional packages are not
# installed the plain ``import main`` raises ``ModuleNotFoundError``.  The stubs
# below live in ``sys.modules`` **only while ``main`` is being imported** and are
# removed again afterwards, so sibling suites discovered by
# ``python -m tools.regression`` keep seeing the real modules (or the very same
# ``ModuleNotFoundError`` they saw before).  When PySide6 *is* installed,
# ``import main`` runs normally with zero stubbing.
# ---------------------------------------------------------------------------

_MISSING = object()

# Optional third-party roots that only the GUI / capture shell needs.
_STUB_ROOTS = ("PySide6", "qfluentwidgets", "rapidocr", "rapidocr_onnxruntime",
               "windows_capture")

# Desktop-only app modules stubbed on the fallback path.
_APP_STUBS = ("app.overlay", "app.capture", "app.fill", "app.autoscroll")

_PYSIDE_STUBS = ("PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets")


class _StubObject:
    """Permissive stand-in: usable as a class, a callable and an attribute bag."""

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def __call__(self, *_args, **_kwargs):
        return _StubObject()

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _StubObject()


def _stub_module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__["__eqreply_stub__"] = True

    def __getattr__(attr: str, _module_name: str = name):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(f"{_module_name}.{attr}")
        return _StubObject

    module.__dict__["__getattr__"] = __getattr__
    return module


def _stubbable(name: str) -> bool:
    if not name:
        return False
    if name == "app" or name.startswith("app."):
        return True
    return any(name == root or name.startswith(root + ".") for root in _STUB_ROOTS)


def _import_main():
    """Import ``main``, falling back to temporary stubs when the GUI stack is absent."""
    try:
        import main as module  # noqa: PLC0415

        return module
    except ModuleNotFoundError:
        pass

    saved_modules: dict[str, object] = {}
    saved_attrs: list[tuple[object, str, object]] = []

    def _install(name: str) -> None:
        if name in saved_modules:
            return
        saved_modules[name] = sys.modules.get(name, _MISSING)
        stub = _stub_module(name)
        sys.modules[name] = stub
        parent_name, _, leaf = name.rpartition(".")
        parent = sys.modules.get(parent_name) if parent_name else None
        if parent is not None and leaf:
            saved_attrs.append((parent, leaf, parent.__dict__.get(leaf, _MISSING)))
            setattr(parent, leaf, stub)

    try:
        for name in _APP_STUBS:
            _install(name)
        for _attempt in range(12):
            sys.modules.pop("main", None)
            try:
                import main as module  # noqa: PLC0415
            except ModuleNotFoundError as exc:
                missing = getattr(exc, "name", "") or ""
                if not _stubbable(missing):
                    raise
                _install(missing)
                if missing == "PySide6":
                    for sub in _PYSIDE_STUBS:
                        _install(sub)
                continue
            return module
        raise ModuleNotFoundError("main could not be imported even with stubs")
    finally:
        for name, original in saved_modules.items():
            if original is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original  # type: ignore[assignment]
        for parent, leaf, original in saved_attrs:
            if original is _MISSING:
                try:
                    delattr(parent, leaf)
                except AttributeError:
                    pass
            else:
                setattr(parent, leaf, original)


main = _import_main()  # noqa: E402  (needs _ROOT on sys.path)

CHAT = "虚构会话甲"

_PLACEHOLDERS = dict(getattr(data_boundary, "_PLACEHOLDERS", {}))

BENIGN_CHAT = (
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

# One fictional payload carrying every sensitive category at once.
SECRET_TURN = (
    "身份证 110101199003071234 银行卡 6222021234567890 "
    "密钥 sk-abcdefghijklmnop 邮箱 a.b@example.com "
    "密码是 hunter2xyz 验证码 482913 "
    "家庭住址是 上海市徐汇区漕溪北路 88 号 3 单元 502 室"
)
RAW_SECRETS = (
    "13800138000",
    "110101199003071234",
    "6222021234567890",
    "sk-abcdefghijklmnop",
    "a.b@example.com",
    "hunter2xyz",
    "482913",
    "上海市徐汇区漕溪北路 88 号 3 单元 502 室",
)

SUMMARY_MESSAGES = (
    {"who": "her", "text": "我在医院上班"},
    {"who": "me", "text": "那你注意休息"},
    {"who": "her", "text": "明天晚上八点地铁口见面"},
    {"who": "me", "text": "好，我准时到"},
    {"who": "her", "text": "我喜欢喝红茶"},
    {"who": "her", "text": "周末一起去看展"},
    {"who": "her", "text": "我的手机号是 13800138000"},
    {"who": "her", "text": "我的登录密码是 hunter2xyz"},
)

PROOFREAD_MESSAGES = (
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


# ---------------------------------------------------------------------------
# Zero-egress spies
# ---------------------------------------------------------------------------


class _EgressSpy:
    """Records any attempted outbound call and fails hard."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def urlopen(self, *args, **kwargs):
        self.calls.append(("urllib.request.urlopen", args, kwargs))
        raise AssertionError("urllib egress attempted in an offline test")

    def sdk(self, kind: str):
        def factory(*args, **kwargs):
            self.calls.append((kind, args, kwargs))
            raise AssertionError(f"cloud SDK egress attempted in an offline test: {kind}")

        return factory


def _fake_sdk_modules(spy: _EgressSpy) -> dict:
    openai_mod = types.ModuleType("openai")
    openai_mod.OpenAI = spy.sdk("openai.OpenAI")

    anthropic_mod = types.ModuleType("anthropic")
    anthropic_mod.Anthropic = spy.sdk("anthropic.Anthropic")

    genai_types = types.ModuleType("google.genai.types")

    class _Bag:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    for name in ("HttpOptions", "GenerateContentConfig", "ThinkingConfig", "Content", "Part"):
        setattr(genai_types, name, _Bag)

    genai_mod = types.ModuleType("google.genai")
    genai_mod.Client = spy.sdk("google.genai.Client")
    genai_mod.types = genai_types

    google_mod = types.ModuleType("google")
    google_mod.genai = genai_mod

    typesafe_mod = types.ModuleType("typesafe_sdk")
    typesafe_mod.TypeSafeClient = spy.sdk("typesafe_sdk.TypeSafeClient")

    return {
        "openai": openai_mod,
        "anthropic": anthropic_mod,
        "google": google_mod,
        "google.genai": genai_mod,
        "google.genai.types": genai_types,
        "typesafe_sdk": typesafe_mod,
    }


# ---------------------------------------------------------------------------
# Recording cloud boundary (hybrid manifest test)
# ---------------------------------------------------------------------------


class _RecordingCloud:
    """Fake SDK / urllib boundary that records exactly what would leave the machine."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.payloads: dict[str, str] = {}

    # -- SDK factories ----------------------------------------------------
    def _openai_client(self, **_kwargs):
        recorder = self

        class _Completions:
            def create(self, **call):
                recorder.calls.append(("openai", call))
                recorder.payloads["openai"] = json.dumps(call, ensure_ascii=False, default=str)
                return types.SimpleNamespace(
                    choices=[types.SimpleNamespace(
                        message=types.SimpleNamespace(content='["甲","乙","丙"]'))],
                    usage=None,
                )

        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=_Completions()))

    def _anthropic_client(self, **_kwargs):
        recorder = self

        class _Messages:
            def create(self, **call):
                recorder.calls.append(("anthropic", call))
                recorder.payloads["anthropic"] = json.dumps(call, ensure_ascii=False, default=str)
                return types.SimpleNamespace(
                    content=[types.SimpleNamespace(type="text", text="嗯")])

        return types.SimpleNamespace(messages=_Messages())

    def _gemini_client(self, **_kwargs):
        recorder = self

        class _Models:
            def generate_content(self, **call):
                recorder.calls.append(("gemini", call))
                config = call.get("config")
                contents = call.get("contents") or []
                recorder.payloads["gemini"] = json.dumps(
                    {
                        "system": getattr(config, "system_instruction", ""),
                        "contents": [
                            getattr(getattr(item, "parts", [None])[0], "text", "")
                            for item in contents
                        ],
                    },
                    ensure_ascii=False,
                    default=str,
                )
                return types.SimpleNamespace(text="嗯")

        return types.SimpleNamespace(models=_Models())

    def _typesafe_client(self, **_kwargs):
        recorder = self

        class _Client:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def system_one(self, state, _questions, **_kw):
                recorder.calls.append(("typesafe", state))
                recorder.payloads["typesafe"] = json.dumps(state, ensure_ascii=False, default=str)
                return types.SimpleNamespace(
                    answers={},
                    usage=types.SimpleNamespace(input_tokens=1, output_tokens=1),
                )

        return _Client()

    # -- urllib (OpenRouter decisions + embeddings) -----------------------
    def urlopen(self, request, timeout=None):
        url = getattr(request, "full_url", str(request))
        data = getattr(request, "data", None)
        body = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else str(data)
        self.calls.append(("urllib", url))
        self.payloads.setdefault("urllib", "")
        self.payloads["urllib"] += body
        if url.endswith("/embeddings"):
            try:
                texts = json.loads(body).get("input") or []
            except (TypeError, ValueError):
                texts = []
            payload = {"data": [{"index": i, "embedding": [0.1, 0.2]} for i in range(len(texts))]}
        else:
            payload = {"answers": {}, "usage": {}}
        return io.BytesIO(json.dumps(payload).encode("utf-8"))

    def modules(self) -> dict:
        openai_mod = types.ModuleType("openai")
        openai_mod.OpenAI = lambda **kwargs: self._openai_client(**kwargs)

        anthropic_mod = types.ModuleType("anthropic")
        anthropic_mod.Anthropic = lambda **kwargs: self._anthropic_client(**kwargs)

        genai_types = types.ModuleType("google.genai.types")

        class _Bag:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        for name in ("HttpOptions", "GenerateContentConfig", "ThinkingConfig", "Content", "Part"):
            setattr(genai_types, name, _Bag)

        genai_mod = types.ModuleType("google.genai")
        genai_mod.Client = lambda **kwargs: self._gemini_client(**kwargs)
        genai_mod.types = genai_types

        google_mod = types.ModuleType("google")
        google_mod.genai = genai_mod

        typesafe_mod = types.ModuleType("typesafe_sdk")
        typesafe_mod.TypeSafeClient = lambda **kwargs: self._typesafe_client(**kwargs)

        return {
            "openai": openai_mod,
            "anthropic": anthropic_mod,
            "google": google_mod,
            "google.genai": genai_mod,
            "google.genai.types": genai_types,
            "typesafe_sdk": typesafe_mod,
        }


# ---------------------------------------------------------------------------
# Base test case
# ---------------------------------------------------------------------------


class _BoundaryTestCase(unittest.TestCase):
    def setUp(self) -> None:
        data_boundary.reset_runtime_state()
        self._block_sockets()
        self._reset_pool()

    def tearDown(self) -> None:
        data_boundary.reset_runtime_state()

    # -- environment ------------------------------------------------------
    def _block_sockets(self) -> None:
        original_connect = socket.socket.connect
        original_connect_ex = socket.socket.connect_ex

        def _blocked(*_args, **_kwargs):
            raise AssertionError("network egress forbidden in offline tests")

        socket.socket.connect = _blocked  # type: ignore[assignment]
        socket.socket.connect_ex = _blocked  # type: ignore[assignment]

        def _restore() -> None:
            socket.socket.connect = original_connect  # type: ignore[assignment]
            socket.socket.connect_ex = original_connect_ex  # type: ignore[assignment]

        self.addCleanup(_restore)

    def _reset_pool(self) -> None:
        pool = runtime.pool
        snapshot = {
            "active": pool.active,
            "busy": pool.busy,
            "quiet": pool.quiet,
            "health": dict(pool.health),
            "closed": pool.closed,
            "no_stream": set(pool.no_stream),
        }
        pool.active = 0
        pool.busy = False
        pool.quiet = 0.0
        pool.health = {}
        pool.closed = False
        pool.no_stream = set()

        def _restore() -> None:
            pool.active = snapshot["active"]
            pool.busy = snapshot["busy"]
            pool.quiet = snapshot["quiet"]
            pool.health = snapshot["health"]
            pool.closed = snapshot["closed"]
            pool.no_stream = snapshot["no_stream"]

        self.addCleanup(_restore)

    def _patch(self, target, attribute, value, *, create: bool = False):
        patcher = patch.object(target, attribute, value, create=create)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _write_config(self, config: dict) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "config.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(config, handle, ensure_ascii=False)
        return path

    def _start_app_patches(self, config: dict | None = None, store=None) -> str:
        path = self._write_config(config or {"schema": 2, "inference_mode": "local_only"})
        self._patch(app_settings, "_CONFIG", path)
        self._patch(app_settings, "_read_env", lambda name: "")
        self._patch(app_settings, "_get_key", lambda name: "")
        self._patch(app_settings, "_set_key", lambda env, value: None)
        self._patch(app_settings, "_notify_env", lambda: None)

        self._patch(main, "memory_store", store)
        self._patch(main, "chats", {})
        self._patch(main, "state", {"backfill": False, "job": None, "chat": "", "area": None})
        self._patch(main, "ov", Mock(), create=True)
        self._patch(main, "results", queue.Queue())
        self._patch(main, "summary_jobs", set())
        self._patch(main, "review_jobs", set())
        self._patch(main, "warm_jobs", set())
        self._patch(main, "preferences", None)
        self._patch(main, "judge_slots", threading.BoundedSemaphore(2))
        self._patch(main, "draft_slots", threading.BoundedSemaphore(3))
        return path

    @contextlib.contextmanager
    def _offline(self):
        spy = _EgressSpy()
        with patch.dict(sys.modules, _fake_sdk_modules(spy)), \
                patch.object(urllib.request, "urlopen", spy.urlopen):
            yield spy


# ---------------------------------------------------------------------------
# 1. Stage inventory
# ---------------------------------------------------------------------------


class StageInventoryTests(_BoundaryTestCase):
    def test_stage_inventory_covers_all_six_stages(self):
        inventory = data_boundary.STAGE_INVENTORY
        stages = ("ocr", "intent", "summarization", "proofreading", "retrieval", "drafting")
        self.assertEqual(len(stages), 6)
        self.assertEqual(set(inventory), set(stages))
        self.assertEqual(set(data_boundary.PIPELINE_STAGES), set(stages))

        ocr = inventory["ocr"]
        self.assertIs(ocr["always_local"], True)
        self.assertEqual(list(ocr["outbound_fields"]), [])
        self.assertEqual(ocr["local_destination"], "local")
        self.assertEqual(ocr["hybrid_destination"], "local")

        for stage in ("intent", "summarization", "proofreading", "retrieval", "drafting"):
            with self.subTest(stage=stage):
                row = inventory[stage]
                self.assertIs(row["always_local"], False)
                for key in ("local_component", "cloud_component", "outbound_fields",
                            "excluded_fields", "local_fallback_zh"):
                    self.assertIn(key, row)
                    self.assertTrue(row[key], f"{stage}.{key} must be documented")
                self.assertEqual(row["local_destination"], "local")
                self.assertEqual(row["hybrid_destination"], "cloud")
        self.assertNotIn("ocr", data_boundary.CLOUD_ELIGIBLE_STAGES)


# ---------------------------------------------------------------------------
# 2. Settings persistence / fail-closed
# ---------------------------------------------------------------------------


class SettingsModeTests(_BoundaryTestCase):
    def test_settings_mode_persistence_and_fail_closed(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = os.path.join(tmp.name, "config.json")

        with patch.object(app_settings, "_CONFIG", cfg), \
                patch.object(app_settings, "_read_env", lambda name: ""), \
                patch.object(app_settings, "_get_key", lambda name: ""), \
                patch.object(app_settings, "_set_key", lambda env, value: None), \
                patch.object(app_settings, "_notify_env", lambda: None):
            # missing inference_mode → backward-compatible hybrid default
            self.assertEqual(app_settings.inference_mode(), data_boundary.MODE_HYBRID)
            self.assertEqual(data_boundary.get_mode(), data_boundary.MODE_HYBRID)

            # explicit local_only persists to disk and updates runtime state
            app_settings.save(inference_mode_text="local_only")
            with open(cfg, encoding="utf-8") as handle:
                on_disk = json.load(handle)
            self.assertEqual(on_disk["inference_mode"], "local_only")
            self.assertEqual(on_disk["schema"], 2)
            self.assertEqual(app_settings.inference_mode(), data_boundary.MODE_LOCAL_ONLY)
            self.assertEqual(data_boundary.get_mode(), data_boundary.MODE_LOCAL_ONLY)

            # invalid string fails closed to local_only
            app_settings.save(inference_mode_text="invalid_mode")
            with open(cfg, encoding="utf-8") as handle:
                on_disk = json.load(handle)
            self.assertEqual(on_disk["inference_mode"], data_boundary.MODE_LOCAL_ONLY)
            self.assertEqual(app_settings.inference_mode(), data_boundary.MODE_LOCAL_ONLY)
            self.assertEqual(data_boundary.get_mode(), data_boundary.MODE_LOCAL_ONLY)

            # cloud_stages strips ocr and unknown names
            app_settings.save(inference_mode_text="hybrid",
                              cloud_stages_list=["ocr", "drafting", "bogus", "drafting"])
            self.assertEqual(app_settings.cloud_stages(), ("drafting",))
            with open(cfg, encoding="utf-8") as handle:
                on_disk = json.load(handle)
            self.assertEqual(on_disk["cloud_stages"], ["drafting"])
            self.assertEqual(data_boundary.get_cloud_stages(), ("drafting",))
            self.assertEqual(data_boundary.get_mode(), data_boundary.MODE_HYBRID)

            # None keeps the current values
            app_settings.save()
            self.assertEqual(app_settings.inference_mode(), data_boundary.MODE_HYBRID)
            self.assertEqual(app_settings.cloud_stages(), ("drafting",))


# ---------------------------------------------------------------------------
# 3. Redaction
# ---------------------------------------------------------------------------


class RedactionTests(_BoundaryTestCase):
    def test_redaction_all_eight_categories_and_no_false_positives(self):
        cases = (
            ("phone_number", "手机号 13800138000", "13800138000"),
            ("phone_number", "手机号 +86 139-1234-5678", "139-1234-5678"),
            ("phone_number", "座机 010-88886666", "010-88886666"),
            ("id_card", "身份证 110101199003071234", "110101199003071234"),
            ("bank_card", "卡号 6222021234567890", "6222021234567890"),
            ("bank_card", "信用卡 6222 0212 3456 7890", "6222 0212 3456 7890"),
            ("bank_card", "cvv: 123", "123"),
            ("api_key_or_token", "密钥 sk-abcdefghijklmnop", "sk-abcdefghijklmnop"),
            ("api_key_or_token", "ghp_abcdefghijklmnopqrstuvwx", "ghp_abcdefghijklmnopqrstuvwx"),
            ("api_key_or_token", "AIzaSyA1234567890abcdefghijklmnop",
             "AIzaSyA1234567890abcdefghijklmnop"),
            ("api_key_or_token", "token 是 Bearer abcdefghij1234567890",
             "Bearer abcdefghij1234567890"),
            ("email", "邮箱 a.b+c@example.com", "a.b+c@example.com"),
            ("password", "登录密码是 hunter2xyz", "hunter2xyz"),
            ("password", "password: Tr0ub4dor", "Tr0ub4dor"),
            ("verification_code", "验证码 482913", "482913"),
            ("verification_code", "取件码 5521", "5521"),
            ("verification_code", "otp 839201", "839201"),
            ("private_address", "家庭住址是 上海市徐汇区漕溪北路 88 号 3 单元 502 室",
             "上海市徐汇区漕溪北路 88 号 3 单元 502 室"),
        )
        self.assertEqual(len({case[0] for case in cases}), 8)

        for category, text, raw in cases:
            with self.subTest(category=category, text=text):
                result = data_boundary.redact_text(text)
                self.assertNotIn(raw, result.text)
                self.assertIn(_PLACEHOLDERS[category], result.text)
                self.assertGreaterEqual(result.counts.get(category, 0), 1)
                self.assertIn(category, result.categories)
                self.assertEqual(result.total_redactions, sum(result.counts.values()))

        # counts are accurate, not just non-zero
        exact = data_boundary.redact_text("手机号 13800138000")
        self.assertEqual(exact.counts, {"phone_number": 1})
        self.assertEqual(exact.total_redactions, 1)

        # a live provider env var value is redacted as a key
        with patch.dict(os.environ, {"LLM_API_KEY": "live-secret-value-123"}):
            result = data_boundary.redact_text("环境里的 live-secret-value-123 别外传")
            self.assertNotIn("live-secret-value-123", result.text)
            self.assertIn(_PLACEHOLDERS["api_key_or_token"], result.text)

        # benign chat is untouched
        for text in BENIGN_CHAT:
            with self.subTest(benign=text):
                result = data_boundary.redact_text(text)
                self.assertEqual(result.text, text)
                self.assertEqual(result.total_redactions, 0)
                self.assertEqual(result.counts, {})

        # redact_payload walks nested dict / list / tuple and leaks nothing
        payload = {
            "note": "手机号 13800138000",
            "items": [
                "邮箱 a.b+c@example.com",
                ("密码是 hunter2xyz", {"id": "身份证 110101199003071234"}),
            ],
            "count": 3,
            "flag": True,
        }
        redacted, summary = data_boundary.redact_payload(payload)
        self.assertIsInstance(redacted["items"][1], tuple)
        self.assertEqual(redacted["count"], 3)
        self.assertIs(redacted["flag"], True)
        blob = json.dumps(redacted, ensure_ascii=False, default=str)
        summary_blob = json.dumps(summary, ensure_ascii=False)
        for raw in ("13800138000", "a.b+c@example.com", "hunter2xyz", "110101199003071234"):
            self.assertNotIn(raw, blob)
            self.assertNotIn(raw, summary_blob)
        self.assertGreaterEqual(summary["total_redactions"], 4)
        self.assertEqual(summary["total_redactions"], sum(summary["counts"].values()))


# ---------------------------------------------------------------------------
# 4-6. local_only zero egress
# ---------------------------------------------------------------------------


class LocalOnlyZeroEgressTests(_BoundaryTestCase):
    def test_local_only_zero_egress_normal_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = memory_core.MemoryStore(tmp)
            store.append(CHAT, [("her", "周末一起去爬山吗"),
                                ("me", "行，八点地铁口"),
                                ("her", "猫粮记得买")])
            self._start_app_patches({"schema": 2, "inference_mode": "local_only"}, store=store)
            data_boundary.set_mode(data_boundary.MODE_LOCAL_ONLY)

            with self._offline() as spy:
                self.assertEqual(data_boundary.get_mode(), data_boundary.MODE_LOCAL_ONLY)

                # core.engine.analyze — local intent + local drafting, no ask()
                analysed = engine.analyze([("her", "周末一起去爬山吗")], "")
                self.assertTrue(analysed["candidates"])

                # core.fast.live / core.fast.generate
                live = fast.live([("her", "晚安")], "",
                                 deadline=time.monotonic() + 30,
                                 publish=lambda value: None,
                                 stale=lambda: False,
                                 provider="deepseek", model="m", base_url="",
                                 keep=20, note="", target=None, memory=None)
                self.assertEqual(live["source"], "local_only")
                generated = fast.generate([("her", "晚安")], "",
                                          provider="deepseek", model="m", base_url="",
                                          keep=20, note="", target=None, memory=None,
                                          timeout=5)
                self.assertEqual(generated["source"], "local_only")

                # core.semantic — local keyword hits, warm-up skipped
                hits = semantic.hybrid_retrieve(store, CHAT, ["猫粮"], top_k=3)
                self.assertTrue(hits)
                self.assertTrue(any("猫粮" in str(m.get("text")) for m in hits))
                warmed = semantic.warm_cache(store, CHAT)
                self.assertEqual(warmed.get("skipped"), "local_only")

                # app.update — no request at all
                self.assertIsNone(app_update.check_latest("1.0.0"))

                # hard gates
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    llm.chat("openai", "https://api.example.invalid/v1", "k", "m", "S", ["U"])
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    llm.list_models("openai", "https://api.example.invalid/v1", "k")
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    jev_client.ask({"chat": {}}, dict(questions.JUDGE_QUESTIONS))
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    jev_client.list_models("openrouter", "k")
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    memory_core.summarize_messages(
                        "", [{"who": "her", "text": "hi"}], provider="deepseek")
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    memory_core.proofread_archive(store, CHAT, provider="deepseek", force=True)

                # main.* — local keyword retrieval only, background jobs refuse
                main.prepare_memory(CHAT, [("her", "猫粮记得买")])
                main.maybe_summarize(CHAT)
                self.assertFalse(main.maybe_proofread(CHAT))
                self.assertFalse(main.warm_semantics_bg(CHAT))
                main.check_update_bg()
                with self.assertRaises(RuntimeError):
                    main.start_rebuild(CHAT, store.load(CHAT)["messages"], lambda *_a: None)

                self.assertEqual(spy.calls, [])

    def test_local_only_zero_egress_fallback_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = memory_core.MemoryStore(tmp)
            store.append(CHAT, [("her", "第一条")])
            store.merge_backfill(CHAT, [("her", "更早的一条"), ("her", "更早的第二条")])
            self.assertTrue(any(m.get("needs_proofread")
                                for m in store.load(CHAT)["messages"]))
            self._start_app_patches({"schema": 2, "inference_mode": "local_only"}, store=store)
            data_boundary.set_mode(data_boundary.MODE_LOCAL_ONLY)

            with self._offline() as spy:
                # Stage A failing locally must NOT fall back to the Stage C cloud ask()
                with patch.object(engine, "ask",
                                  side_effect=AssertionError("cloud ask() must not run")) as ask_spy, \
                        patch.object(data_boundary, "local_classify_intent",
                                     side_effect=RuntimeError("local stage A failed")):
                    with self.assertRaises(RuntimeError):
                        engine.analyze([("her", "你根本没在听我说")], "")
                ask_spy.assert_not_called()

                # llm.chat variants all refuse before touching an SDK
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    llm.chat("openai", "https://api.example.invalid/v1", "k", "m", "S", ["U"],
                             fast=True)
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    llm.chat("openai", "https://api.example.invalid/v1", "k", "m", "S", ["U"],
                             on_chunk=lambda text: None)
                for protocol in ("anthropic", "gemini"):
                    with self.subTest(protocol=protocol):
                        with self.assertRaises(data_boundary.LocalOnlyEgressError):
                            llm.chat(protocol, "https://api.example.invalid/v1", "k", "m",
                                     "S", ["U"], fast=True)
                        with self.assertRaises(data_boundary.LocalOnlyEgressError):
                            llm.list_models(protocol, "https://api.example.invalid/v1", "k")

                # embeddings called directly
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    semantic._embed_batch(["甲"], model="m",
                                          base="https://api.example.invalid/v1", key="k")

                # proofreading with needs_proofread messages
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    memory_core.proofread_archive(store, CHAT, provider="deepseek")

                # main.insight_bg without JEV_API_KEY → local insight, zero cloud calls
                self.assertFalse(app_settings.has_jev_key())
                job = {"msgs": [("her", "你根本没在听我说")], "target": None, "keep": 20}
                main.insight_bg(job, None)
                _origin, kind, answers = main.results.get_nowait()
                self.assertEqual(kind, "insight")
                self.assertTrue(answers)

                # main.start_analyze without LLM_API_KEY must not refuse and must not egress
                self.assertFalse(app_settings.has_llm_key())
                main.start_analyze(CHAT, [("her", "你根本没在听我说")])
                self.assertIsNotNone(main.state.get("job"))
                main.ov.set_busy.assert_called()

                self.assertEqual(spy.calls, [])

    def test_local_only_zero_egress_after_simulated_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = memory_core.MemoryStore(tmp)
            store.append(CHAT, [("her", "周末一起去爬山吗")])
            path = self._start_app_patches({"schema": 2, "inference_mode": "local_only"},
                                           store=store)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"schema": 2, "inference_mode": "local_only"}, handle,
                          ensure_ascii=False)

            with self._offline() as spy:
                # cold process restart: runtime state falls back to the default
                data_boundary.reset_runtime_state()
                self.assertEqual(data_boundary.get_mode(), data_boundary.MODE_HYBRID)
                mode, _stages = app_settings.sync_data_boundary()
                self.assertEqual(mode, data_boundary.MODE_LOCAL_ONLY)
                self.assertEqual(data_boundary.get_mode(), data_boundary.MODE_LOCAL_ONLY)

                for name, runner in (
                    ("prepare_memory",
                     lambda: main.prepare_memory(CHAT, [("her", "周末一起去爬山吗")])),
                    ("maybe_summarize", lambda: main.maybe_summarize(CHAT)),
                    ("start_analyze",
                     lambda: main.start_analyze(CHAT, [("her", "周末一起去爬山吗")])),
                ):
                    with self.subTest(entrypoint=name):
                        data_boundary.reset_runtime_state()
                        self.assertEqual(data_boundary.get_mode(), data_boundary.MODE_HYBRID)
                        runner()
                        self.assertEqual(data_boundary.get_mode(),
                                         data_boundary.MODE_LOCAL_ONLY)

                self.assertEqual(spy.calls, [])


# ---------------------------------------------------------------------------
# 7-8. Hybrid allowlist / manifests
# ---------------------------------------------------------------------------


class HybridBoundaryTests(_BoundaryTestCase):
    def test_hybrid_per_stage_cloud_stages_allowlist(self):
        mode, stages = data_boundary.set_mode(data_boundary.MODE_HYBRID,
                                              cloud_stages=["drafting"])
        self.assertEqual(mode, data_boundary.MODE_HYBRID)
        self.assertEqual(stages, ("drafting",))
        self.assertTrue(data_boundary.allows_cloud("drafting"))
        self.assertEqual(data_boundary.stage_destination("drafting"), "cloud")

        for stage in ("intent", "retrieval", "summarization", "proofreading", "ocr"):
            with self.subTest(stage=stage):
                self.assertFalse(data_boundary.allows_cloud(stage))
                self.assertEqual(data_boundary.stage_destination(stage), "local")
                with self.assertRaises(data_boundary.LocalOnlyEgressError):
                    data_boundary.require_cloud_allowed(stage,
                                                       "https://api.example.invalid/v1")

    def test_hybrid_outbound_manifest_and_redaction_before_dispatch(self):
        data_boundary.set_mode(data_boundary.MODE_HYBRID)
        data_boundary.clear_manifests()
        cloud = _RecordingCloud()

        state = {"chat": {"messages": [{"from": "her", "text": SECRET_TURN}],
                          "context_note": "手机号 13800138000"}}

        with patch.dict(sys.modules, cloud.modules()), \
                patch.object(urllib.request, "urlopen", cloud.urlopen), \
                patch.object(jev_client, "_api_key", lambda env="": "offline-key"), \
                patch.object(semantic, "_api_key", lambda env="": "offline-key"):
            llm._fast_client.cache_clear()
            try:
                llm.chat("openai", "https://user:pass@api.example.invalid/v1?token=abc123",
                         "k", "m", "系统提示：我的手机号 13800138000", [SECRET_TURN],
                         fast=True)
                llm.chat("anthropic", "https://api.example.invalid/v1",
                         "k", "m", "系统提示：我的手机号 13800138000", [SECRET_TURN],
                         fast=True)
                llm.chat("gemini", "", "k", "m", "系统提示：我的手机号 13800138000",
                         [SECRET_TURN], fast=True)
                jev_client.ask(state, dict(questions.JUDGE_QUESTIONS))
                jev_client.ask(state, dict(questions.JUDGE_QUESTIONS),
                               provider="typesafe", model="jev-latest")
                semantic.embed_texts([SECRET_TURN])
            finally:
                llm._fast_client.cache_clear()

        # every protocol was actually exercised
        kinds = {call[0] for call in cloud.calls}
        self.assertLessEqual({"openai", "anthropic", "gemini", "typesafe", "urllib"}, kinds)

        # spies only ever saw redacted payloads
        for name, blob in cloud.payloads.items():
            with self.subTest(boundary=name):
                self.assertTrue(blob)
                for raw in RAW_SECRETS:
                    self.assertNotIn(raw, blob)

        manifests = data_boundary.recent_manifests(50)
        stages = {manifest["stage"] for manifest in manifests}
        self.assertLessEqual({"drafting", "intent", "retrieval"}, stages)

        for manifest in manifests:
            with self.subTest(stage=manifest["stage"]):
                self.assertNotIn("?", manifest["endpoint"])
                self.assertNotIn("@", manifest["endpoint"])
                self.assertTrue(manifest["fields_included"])
                self.assertTrue(manifest["fields_excluded"])
                self.assertGreater(manifest["redacted_count"], 0)
                self.assertTrue(manifest["redacted_categories"])
                self.assertTrue(manifest["redacted_counts"])
                blob = json.dumps(manifest, ensure_ascii=False)
                for raw in RAW_SECRETS:
                    self.assertNotIn(raw, blob)


# ---------------------------------------------------------------------------
# 9. Local helpers
# ---------------------------------------------------------------------------


class LocalHelperTests(_BoundaryTestCase):
    def test_local_helpers_schema_and_behavior(self):
        turns = (
            [("her", "刚才差点被车撞了，手还在抖")],
            [("her", "你根本没在听我说")],
            [("her", "把验证码发我一下")],
            [("her", "我想静静，先别问了")],
            [("her", "周末一起去爬山吗")],
            [("her", "最近在哪发财呢")],
            [("her", "晚安")],
            [("her", "今天天气不错")],
        )
        for messages in turns:
            with self.subTest(latest=messages[-1][1]):
                out = data_boundary.local_classify_intent(list(messages), keep=20)
                answers = out["answers"]
                self.assertEqual(set(answers), set(questions.JUDGE_QUESTIONS))
                for name, spec in questions.JUDGE_QUESTIONS.items():
                    answer = answers[name]
                    self.assertEqual(answer["type"], spec["type"])
                    if spec["type"] == "noul":
                        self.assertIsInstance(answer["noul"], (int, float))
                    elif spec["type"] == "choice":
                        self.assertIn(answer["choice"], spec["criteria"])
                    else:
                        self.assertIsInstance(answer["score"], (int, float))
                self.assertEqual(out["source"], "local")
                self.assertTrue(questions.guidance_text(answers))

        # summarization extracts commitments/facts and redacts secrets
        summary = data_boundary.local_summarize_messages(
            "", [dict(m) for m in SUMMARY_MESSAGES], max_chars=1200)
        lines = summary.splitlines()
        self.assertTrue(any(line.startswith("[约定]") and "明天晚上八点地铁口见面" in line
                            for line in lines))
        self.assertTrue(any(line.startswith("[约定]") and "周末一起去看展" in line
                            for line in lines))
        self.assertTrue(any(line.startswith("[事实]") and "我在医院上班" in line
                            for line in lines))
        self.assertTrue(any(line.startswith("[事实]") and "我喜欢喝红茶" in line
                            for line in lines))
        self.assertNotIn("13800138000", summary)
        self.assertNotIn("hunter2xyz", summary)
        self.assertIn(_PLACEHOLDERS["phone_number"], summary)
        self.assertIn(_PLACEHOLDERS["password"], summary)

        # proofreading fixes whitespace and drops short OCR noise
        proofed = data_boundary.local_proofread_messages(
            [dict(m) for m in PROOFREAD_MESSAGES], force=True)
        self.assertEqual(set(proofed["deleted_ids"]), {3, 6})
        whitespace_ids = {int(c["id"]) for c in proofed["corrections"]
                          if c.get("reason") == "whitespace"}
        self.assertEqual(whitespace_ids, {1, 5, 8})
        touched = {int(c["id"]) for c in proofed["corrections"]} | set(proofed["deleted_ids"])
        for clean_id in (2, 4, 7, 9, 10):
            self.assertNotIn(clean_id, touched)

        # drafting returns three local candidates with no egress
        drafted = data_boundary.local_draft_replies([("her", "晚安")], "",
                                                    target=None, keep=20)
        self.assertEqual(len(drafted["candidates"]), 3)
        self.assertEqual(drafted["source"], "local_only")
        self.assertIs(drafted["data_boundary"]["egress"], False)
        self.assertEqual(drafted["data_boundary"]["destination"], "local")
        ctx = guard.context([("her", "晚安")], None, 20)
        for candidate in drafted["candidates"]:
            self.assertEqual(guard.reason(candidate, ctx), "")


# ---------------------------------------------------------------------------
# 10. Evaluation script
# ---------------------------------------------------------------------------


class EvalScriptTests(_BoundaryTestCase):
    def test_eval_script_runs_offline(self):
        from tools import eval_data_boundary

        report = eval_data_boundary.run_evaluation(repeat=3)
        self.assertEqual(report["meta"]["repeat"], 3)
        self.assertTrue(report["meta"]["offline"])
        self.assertEqual(report["meta"]["network_guard"],
                         "network egress forbidden in offline eval")

        tasks = report["tasks"]
        for name in ("intent", "redaction", "retrieval", "summarization",
                     "proofreading", "drafting"):
            with self.subTest(task=name):
                self.assertIn(name, tasks)
                self.assertIn("local", tasks[name])
                self.assertIn("hybrid_simulated", tasks[name])
                self.assertIn("p50_ms", tasks[name]["local"])
                self.assertIn("p95_ms", tasks[name]["local"])
                self.assertIn("peak_kb", tasks[name]["local"])

        self.assertEqual(tasks["redaction"]["raw_secret_leak_count"], 0)
        self.assertEqual(tasks["summarization"]["secret_leak_count"], 0)
        self.assertEqual(report["egress"]["local_total"], 0)
        self.assertGreater(report["egress"]["hybrid_simulated_total"], 0)

        markdown = eval_data_boundary.format_markdown(report)
        self.assertTrue(markdown.strip())
        self.assertIn("SIMULATED", markdown)
        self.assertIn("| task | path | p50_ms | p95_ms | peak_kb | metrics |", markdown)


if __name__ == "__main__":
    unittest.main()
