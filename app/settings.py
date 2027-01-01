# -*- coding: utf-8 -*-
"""设置持久化（config schema 2）。key 硬约束（docs/KICKOFF.md #6）：只进环境变量，绝不落文件；其余设置落 config.json。

v2 声音由人设卡 persona + 真实语料决定：
- persona：我的人设卡（自由文本，默认空，硬上限 6000 字）；
- context_note：对象 / 场景备注（自由文本，默认空），只作上下文，不决定语气；
- 旧的 relationship / style 不再写入配置，只在迁移时读：
  - 旧 style 合并进 persona 的「我平时怎么说话」小节；
  - 旧 relationship（romantic partners/friends/colleagues/family）映射成中文 context_note，自定义值原样保留；
  - 第一次把旧配置写成 v2 之前，旧文件先备份到 config.json.bak-v1（已有备份不覆盖）。

key 的持久化走 Windows 用户环境变量（注册表 HKCU\\Environment，跟 setx 写的是同一个地方）。
全程只有两把：判断 JEV_API_KEY、起草 LLM_API_KEY，跟选哪家来源无关。
读的时候先看进程环境，没有就直接读注册表——IDE 启动时把环境快照拿走了，之后再 Run 继承的还是旧环境，
只靠 os.environ 会「保存了下次打开还是没有」。"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import sys  # 只为下面这一处：打包后 __file__ 指向临时解包目录，config.json 得放在 exe 旁边才存得住
import tempfile

if __package__ in (None, ""):  # 直接 python app/settings.py 跑自测时也能找到 core/
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.providers import CUSTOM, DRAFT_PROVIDERS, JEV_ENV, JEV_PROVIDERS, LEGACY, LLM_ENV
from core import data_boundary

_ROOT = (os.path.dirname(sys.executable) if getattr(sys, "frozen", False)
         else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CONFIG = os.path.join(_ROOT, "config.json")
_SCHEMA = 2
_PERSONA_LIMIT = 6000  # 人设卡硬上限（core/persona.MAX_PERSONA_CHARS 同一个值）
_DEFAULT_CONTEXT = 20
_DEFAULT_JEV = "openrouter"
_DEFAULT_DRAFT = "deepseek"
_DEFAULT_MEMORY = True  # 长期记忆：本地存档 + 滚动摘要 + 相关历史检索
_DEFAULT_INFERENCE_MODE = "hybrid"  # 数据边界：默认混合模式，出网前必过脱敏与清单

# 旧 relationship 值 → 中文 context_note（v1 迁移用）；不在表里的自定义关系原样保留
_RELATIONSHIP_NOTES = {
    "romantic partners": "恋人",
    "friends": "朋友",
    "colleagues": "同事",
    "family": "家人",
}
_STYLE_SECTION = "## 我平时怎么说话"


def _load() -> dict:
    """读整份 config.json；缺失/损坏一律当空 dict。每次都重新读文件，改设置不用重启进程。"""
    try:
        # utf-8-sig：兼容带 BOM 的 config.json（PowerShell Set-Content / 某些编辑器会加 BOM），
        # 不加就会 json 解析失败、静默退回空配置。
        with open(_CONFIG, encoding="utf-8-sig") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _read(name: str, default=None):
    """读 config.json 里的一个字段；每次都重新读文件，改设置不用重启进程。"""
    value = _load().get(name)
    return default if value is None else value


def _clean_persona(value) -> str:
    s = str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    return s[:_PERSONA_LIMIT].rstrip()


def _migrate_persona(raw: dict) -> str:
    """v2 有 persona 就认 persona；旧配置没有 persona 时把旧 style 并进「我平时怎么说话」小节。"""
    if "persona" in raw:
        return _clean_persona(raw.get("persona"))
    style = str(raw.get("style") or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not style:
        return ""
    return _clean_persona(f"{_STYLE_SECTION}\n{style}")


def _migrate_context_note(raw: dict) -> str:
    """v2 有 context_note 就认它；旧配置没有时把旧 relationship 映射成中文备注，自定义值原样保留。"""
    if "context_note" in raw:
        return str(raw.get("context_note") or "").strip()
    legacy = str(raw.get("relationship") or "").strip()
    if not legacy:
        return ""
    return _RELATIONSHIP_NOTES.get(legacy, _RELATIONSHIP_NOTES.get(legacy.lower(), legacy))


def persona() -> str:
    """我的人设卡（自由文本，默认空）。旧配置没有 persona 时把旧 style 并进「我平时怎么说话」小节。"""
    return _migrate_persona(_load())


def context_note() -> str:
    """对象 / 场景备注（自由文本，默认空）。旧配置没有 context_note 时由旧 relationship 映射。"""
    return _migrate_context_note(_load())


def _clamp_context(value) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return _DEFAULT_CONTEXT
    return max(3, min(30, n))


def context() -> int:
    """参考上下文条数：起草、判断、排序各看最近多少条消息。3~30，默认 20；缺失/脏数据一律退默认值。"""
    return _clamp_context(_read("context", _DEFAULT_CONTEXT))


def root_dir() -> str:
    """程序根目录（源码根目录或打包后的 exe 所在目录）。"""
    return _ROOT


def data_dir() -> str:
    """应用自己的数据目录（存档等）；跟 config.json 同放在 exe 旁边，便携、不写注册表。"""
    return os.path.join(_ROOT, "data")


EFFORTS = ("", "low", "medium", "high")


def draft_effort():
    value = _read("draft_effort", "")
    return value if value in EFFORTS else ""


def auto_learn() -> bool:
    return _read("auto_learn", False) is True


def reply_samples_enabled() -> bool:
    """个人回复原句样本库独立授权开关：默认关闭，与 auto_learn 完全独立。"""
    return _read("reply_samples_enabled", False) is True


def reply_samples_paused() -> bool:
    """个人回复样本库暂停标记：仅控制暂停采集新样本，默认 False。"""
    return _read("reply_samples_paused", False) is True


def memory_enabled() -> bool:
    """长期记忆总开关：关掉就退回只带最近 context 条，不读也不写存档。"""
    v = _read("memory_enabled", _DEFAULT_MEMORY)
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(v)


def semantic_enabled() -> bool:
    """长期记忆里的语义检索开关；默认开，embedding 失败会自动退回关键词。"""
    v = _read("semantic_enabled", True)
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(v)


def embedding_model() -> str:
    """语义检索用的 OpenRouter embedding 模型；默认 baai/bge-m3（1024 维，中文友好）。"""
    v = str(_read("embedding_model") or "").strip()
    return v or "baai/bge-m3"


def archive_limit() -> int:
    """每个会话最多保留多少条存档；默认 1000，脏数据退默认值。"""
    try:
        n = int(_read("archive_limit", 1000))
    except (TypeError, ValueError):
        return 1000
    return max(100, min(5000, n))


def summary_every() -> int:
    """攒够多少条未摘要消息才更新一次长期记忆卡；默认 20。"""
    try:
        n = int(_read("summary_every", 20))
    except (TypeError, ValueError):
        return 20
    return max(10, min(100, n))


def backfill_pages() -> int:
    """自动补录一次向上滚多少页（每滚一次识别一屏）；默认 20，范围 1~100。"""
    try:
        n = int(_read("backfill_pages", 20))
    except (TypeError, ValueError):
        return 20
    return max(1, min(100, n))


def retrieval_top_k() -> int:
    """每次按当前话题从存档里检索几条旧消息；0 = 关掉检索，默认 4。"""
    try:
        n = int(_read("retrieval_top_k", 4))
    except (TypeError, ValueError):
        return 4
    return max(0, min(8, n))


def language() -> str:
    """配置中选择的界面语言；启动环境变量的覆盖由 i18n 处理。"""
    return str(_read("lang") or "zh").strip().lower()


def jev_provider() -> str:
    """判断模型走哪家：openrouter（默认）或 typesafe 直连。"""
    v = _read("jev_provider")
    return v if v in JEV_PROVIDERS else _DEFAULT_JEV


def jev_model() -> str:
    """判断模型 id；空 = 用该来源的默认模型。"""
    return str(_read("jev_model") or "") or JEV_PROVIDERS[jev_provider()].default


def draft_provider() -> str:
    """起草走哪家（见 core/providers.DRAFT_PROVIDERS）。老配置里的 openrouter/deepseek 照样认。"""
    v = _read("draft_provider")
    return v if v in DRAFT_PROVIDERS else _DEFAULT_DRAFT


def draft_provider_name() -> str:
    return DRAFT_PROVIDERS[draft_provider()].name


def draft_model() -> str:
    """起草模型 id；空 = 用该来源的默认模型（有的来源没有默认，那就得自己选）。"""
    return str(_read("draft_model") or "") or DRAFT_PROVIDERS[draft_provider()].default


def draft_base_url() -> str:
    """自定义来源的 Base URL；其余来源用表里的，这里返回空。"""
    return str(_read("draft_base_url") or "") if draft_provider() in CUSTOM else ""


def reply_target() -> bool:
    """旧配置兼容，当前版本只处理私聊。"""
    return False


def thinking() -> bool:
    """起草时是否开思考模式：慢且贵，默认关。只有 DeepSeek / OpenRouter / Anthropic / Gemini 吃它。"""
    return bool(_read("thinking", False))


def check_update() -> bool:
    """启动时要不要去 GitHub 查一次最新版本号：默认开，只出这一次网，设置里能关。"""
    return bool(_read("check_update", True))


def debug_view() -> bool:
    """调试视图：另开一个窗口实时画识别框。默认关，开了子进程才往队列里送帧。"""
    return bool(_read("debug_view", False))


def inference_mode() -> str:
    """数据边界模式：hybrid（默认）或 local_only；脏值一律失败关闭到 local_only。"""
    return data_boundary.normalize_mode(
        _load().get("inference_mode"), default=_DEFAULT_INFERENCE_MODE)


def cloud_stages() -> tuple[str, ...]:
    """允许出网的阶段；ocr 永远不在里面，脏值直接丢掉。"""
    return data_boundary.normalize_cloud_stages(_load().get("cloud_stages"))


def sync_data_boundary() -> tuple[str, tuple[str, ...]]:
    """把配置里的模式/阶段推进 core.data_boundary 的运行时状态。"""
    return data_boundary.set_mode(inference_mode(), cloud_stages=cloud_stages())


def _read_env(env_name: str) -> str:
    """进程环境优先；没有就读注册表并带进进程环境，之后 core/ 里按 os.environ 读就有了。"""
    v = os.environ.get(env_name, "").strip()
    if not v:
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                v = str(winreg.QueryValueEx(k, env_name)[0]).strip()
        except Exception:  # 非 Windows / 没这个值
            v = ""
        if v:
            os.environ[env_name] = v
    return v


def _get_key(env_name: str) -> str:
    """两把 key 之一。新名字空着就退回老版本按来源存的变量（下次保存会抄进新名字）。"""
    return _read_env(env_name) or _read_env(LEGACY[env_name])


def _set_key(env_name: str, value: str) -> None:
    """只写进程环境 + HKCU\\Environment，不写任何文件。"""
    os.environ[env_name] = value
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, env_name, 0, winreg.REG_SZ, value)
    except Exception:
        pass  # 非 Windows（本机 Mac 开发）走不到，忽略


def _notify_env() -> None:
    """告诉别的进程环境变量变了。不能用 SendMessageTimeout 对 HWND_BROADCAST：
    它会逐个窗口等回复，超时 5 秒还按窗口数累加，保存按钮在界面线程上就卡死。
    SendNotifyMessage 把消息交出去就返回。"""
    try:
        fn = ctypes.windll.user32.SendNotifyMessageW
        fn.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_wchar_p)
        fn.restype = ctypes.c_int
        fn(0xFFFF, 0x001A, 0, "Environment")  # HWND_BROADCAST, WM_SETTINGCHANGE
    except Exception:
        pass


def jev_key() -> str:
    """判断那把 key，两家来源共用。"""
    return _get_key(JEV_ENV)


def has_jev_key() -> bool:
    return bool(jev_key())


def llm_key() -> str:
    """起草那把 key，所有语言模型来源共用。"""
    return _get_key(LLM_ENV)


def has_llm_key() -> bool:
    return bool(llm_key())


has_key = has_jev_key  # 旧名字：界面上「配没配好」问的就是判断模型这把 key


def _backup_path() -> str:
    return _CONFIG + ".bak-v1"


def _backup_v1() -> None:
    """旧配置（没有 schema=2）第一次写成 v2 前，把旧文件原样备份到 config.json.bak-v1；
    已经有备份就不覆盖，保住最早那份 v1。"""
    backup = _backup_path()
    if os.path.exists(backup) or not os.path.exists(_CONFIG):
        return
    shutil.copyfile(_CONFIG, backup)


def save(persona_text: str | None = None, context_note_text: str | None = None,
         context_n: int | None = None, *,
         jev_provider_text: str | None = None, jev_key_text: str | None = None,
         jev_model_text: str | None = None, draft_provider_text: str | None = None,
         llm_key_text: str | None = None, draft_model_text: str | None = None,
         draft_base_url_text: str | None = None, reply_target_on: bool | None = None,
         thinking_on: bool | None = None, check_update_on: bool | None = None,
         debug_view_on: bool | None = None, lang_text: str | None = None,
         effort_text: str | None = None,
         auto_learn_on: bool | None = None,
         reply_samples_enabled_on: bool | None = None,
         reply_samples_paused_on: bool | None = None,
         memory_enabled_on: bool | None = None,
         backfill_pages_n: int | None = None,
         semantic_enabled_on: bool | None = None,
         embedding_model_text: str | None = None,
         inference_mode_text: str | None = None,
         cloud_stages_list: list[str] | tuple[str, ...] | None = None) -> None:
    """每个参数为空/None = 保留当前值。两把 key 写进程环境 + HKCU\\Environment，不写任何文件。

    写出去的始终是 schema 2：schema/persona/context_note/context + 模型与开关，没有 relationship/style。
    读到的旧配置先做内存迁移（旧 style → persona、旧 relationship → 中文 context_note），
    第一次写 v2 前把旧文件备份到 config.json.bak-v1。
    """
    raw = _load()
    jev = jev_provider_text if jev_provider_text in JEV_PROVIDERS else jev_provider()
    draft = draft_provider_text if draft_provider_text in DRAFT_PROVIDERS else draft_provider()
    # 没重填就把老变量里的值抄进新名字，迁移一次性做完（_get_key 已经退回读过老的了）
    wrote_key = False
    for env, typed in ((JEV_ENV, jev_key_text), (LLM_ENV, llm_key_text)):
        value = typed or ("" if _read_env(env) else _get_key(env))
        if value:
            _set_key(env, value)
            wrote_key = True
    if wrote_key:
        _notify_env()
    n = _clamp_context(raw.get("context", _DEFAULT_CONTEXT)) if context_n is None \
        else _clamp_context(context_n)
    # 空串 = 清掉，None = 原样留着（读原始字段，别读补过默认值的那个）
    keep = lambda new, name: str(raw.get(name) or "") if new is None else str(new).strip()
    flag = lambda new, now: now() if new is None else bool(new)
    # 人设/备注：None = 保留现有（旧配置走迁移）；空串 = 清掉
    persona_value = _migrate_persona(raw) if persona_text is None else _clean_persona(persona_text)
    note_value = _migrate_context_note(raw) if context_note_text is None else str(context_note_text).strip()
    # 整个 dict 必须在 open(..., "w") **之前**拼好：open 一上来就把文件截断，
    # 之后再 _read() 读到的是空文件，None 那几项就不是「保留」而是被清空了。
    data = {
        "schema": _SCHEMA,
        "persona": persona_value,
        "context_note": note_value,
        "context": n,
        "jev_provider": jev,
        "jev_model": keep(jev_model_text, "jev_model"),
        "draft_provider": draft,
        "draft_model": keep(draft_model_text, "draft_model"),
        "draft_base_url": keep(draft_base_url_text, "draft_base_url"),
        "thinking": flag(thinking_on, thinking),
        "check_update": flag(check_update_on, check_update),
        "debug_view": flag(debug_view_on, debug_view),
        "draft_effort": keep(effort_text, "draft_effort"),
        "auto_learn": flag(auto_learn_on, auto_learn),
        "reply_samples_enabled": flag(reply_samples_enabled_on, reply_samples_enabled),
        "reply_samples_paused": flag(reply_samples_paused_on, reply_samples_paused),
        "memory_enabled": flag(memory_enabled_on, memory_enabled),
        "semantic_enabled": flag(semantic_enabled_on, semantic_enabled),
        "embedding_model": (embedding_model() if embedding_model_text is None
                            else str(embedding_model_text).strip() or "baai/bge-m3"),
        "backfill_pages": (backfill_pages() if backfill_pages_n is None
                           else max(1, min(100, int(backfill_pages_n)))),
        "inference_mode": (inference_mode() if inference_mode_text is None
                           else data_boundary.normalize_mode(
                               inference_mode_text, default=_DEFAULT_INFERENCE_MODE)),
        "cloud_stages": list(cloud_stages() if cloud_stages_list is None
                             else data_boundary.normalize_cloud_stages(cloud_stages_list)),
    }
    lang = raw.get("lang") if lang_text is None else lang_text.strip().lower()
    if lang is not None:
        data["lang"] = lang
    if raw.get("schema") != _SCHEMA or "relationship" in raw or "style" in raw:
        _backup_v1()  # 旧配置先留一份 config.json.bak-v1；已有备份不覆盖
    parent = os.path.dirname(os.path.abspath(_CONFIG)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
        os.replace(tmp_path, _CONFIG)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    if inference_mode_text is not None or cloud_stages_list is not None:
        sync_data_boundary()


if __name__ == "__main__":
    # ponytail: 不联网、不碰真实 config.json / 环境变量 / 注册表（全部落在临时目录 + mock）。
    # 会坏的地方：旧 backup 覆盖、旧字段没迁进来、新配置又写回 relationship/style、key 落进文件。
    import sys
    import tempfile
    from unittest.mock import patch

    main_mod = sys.modules[__name__]

    assert _clamp_context("15") == 15 and _clamp_context(0) == 3 and _clamp_context(99) == 30
    assert _clamp_context("bad") == 20 and _clamp_context(None) == 20
    assert _migrate_context_note({"relationship": "romantic partners"}) == "恋人"
    assert _migrate_context_note({"relationship": "friends"}) == "朋友"
    assert _migrate_context_note({"relationship": "colleagues"}) == "同事"
    assert _migrate_context_note({"relationship": "family"}) == "家人"
    assert _migrate_context_note({"relationship": "大学室友"}) == "大学室友"  # 自定义原样保留
    assert _migrate_context_note({"relationship": ""}) == ""
    assert _migrate_context_note({"context_note": "新备注", "relationship": "friends"}) == "新备注"
    assert _migrate_persona({"style": "话少，不用标点"}) == "## 我平时怎么说话\n话少，不用标点"
    assert _migrate_persona({"style": ""}) == ""
    assert _migrate_persona({"persona": "新卡", "style": "旧风格"}) == "新卡"  # v2 的 persona 优先
    assert len(_clean_persona("我" * 7000)) == 6000

    with tempfile.TemporaryDirectory() as td:
        cfg = os.path.join(td, "config.json")
        bak = cfg + ".bak-v1"
        set_keys = []

        def fake_set_key(env, value):
            set_keys.append((env, value))

        def old_load():
            with open(cfg, encoding="utf-8") as f:
                return json.load(f)

        def write_old(data):
            with open(cfg, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)

        with patch.object(main_mod, "_CONFIG", cfg), \
             patch.object(main_mod, "_set_key", fake_set_key), \
             patch.object(main_mod, "_notify_env", lambda: None), \
             patch.object(main_mod, "_read_env", lambda name: ""), \
             patch.object(main_mod, "_get_key", lambda name: ""):
            # 1) 全新安装：默认空人设/空备注/上下文 20；保存写 schema 2，不产生备份。
            assert persona() == "" and context_note() == "" and context() == 20
            save()
            fresh = old_load()
            assert fresh["schema"] == 2 and fresh["persona"] == "" and fresh["context_note"] == ""
            assert fresh["context"] == 20
            assert "relationship" not in fresh and "style" not in fresh
            assert not os.path.exists(bak)

            # 2) 旧配置（v1，无 schema）：读取时内存迁移；保存时备份旧文件、写 v2 且不再有旧字段。
            write_old({"relationship": "friends", "context": 10, "style": "话少，基本不用标点",
                       "jev_provider": "openrouter", "jev_model": "typesafe/jev-1.13",
                       "draft_provider": "deepseek", "draft_model": "deepseek-flash",
                       "draft_base_url": "", "reply_target": True, "thinking": False,
                       "check_update": True, "debug_view": False, "lang": "zh"})
            old_text = open(cfg, encoding="utf-8").read()
            assert persona() == "## 我平时怎么说话\n话少，基本不用标点"
            assert context_note() == "朋友" and context() == 10
            save(debug_view_on=False)  # 只改一个开关，人设/备注/上下文都得保留
            assert os.path.exists(bak) and open(bak, encoding="utf-8").read() == old_text
            v2 = old_load()
            assert v2["schema"] == 2
            assert v2["persona"] == "## 我平时怎么说话\n话少，基本不用标点"
            assert v2["context_note"] == "朋友" and v2["context"] == 10
            assert "relationship" not in v2 and "style" not in v2
            assert not reply_target() and v2["draft_model"] == "deepseek-flash"
            assert v2["lang"] == "zh"
            assert persona() == v2["persona"] and context_note() == "朋友"

            # 3) 显式改人设/备注/上下文（越界夹到 30）；旧备份不被覆盖；None 参数保留。
            save(persona_text="## 我是谁\n新人设", context_note_text="大学室友，平时互损",
                 context_n=50)
            v2 = old_load()
            assert v2["persona"] == "## 我是谁\n新人设" and v2["context_note"] == "大学室友，平时互损"
            assert v2["context"] == 30
            assert open(bak, encoding="utf-8").read() == old_text  # 备份始终是最早那份 v1
            save()
            v2 = old_load()
            assert v2["persona"] == "## 我是谁\n新人设" and v2["context_note"] == "大学室友，平时互损"
            assert v2["context"] == 30
            save(context_n=5)
            assert context() == 5 and old_load()["context"] == 5

            # 4) 空串 = 清掉；超长人设截到 6000。
            save(persona_text="x" * 7000, context_note_text="")
            v2 = old_load()
            assert len(v2["persona"]) == 6000 and len(persona()) == 6000
            assert v2["context_note"] == ""
            save(persona_text="", context_note_text="")
            assert persona() == "" and context_note() == ""
            # 长期记忆默认开；显式关闭后保存/重读都保持关闭，None 不改。
            assert memory_enabled() is True
            save(memory_enabled_on=False)
            assert memory_enabled() is False and old_load()["memory_enabled"] is False
            save(memory_enabled_on=True)
            assert memory_enabled() is True
            assert semantic_enabled() is True and embedding_model() == "baai/bge-m3"
            save(semantic_enabled_on=False)
            assert semantic_enabled() is False
            save(semantic_enabled_on=True)
            assert semantic_enabled() is True
            assert archive_limit() == 1000 and summary_every() == 20 and retrieval_top_k() == 4

            # 5) key 只进环境/注册表，绝不落进 config.json。
            set_keys.clear()
            save(jev_key_text="secret-jev-key", llm_key_text="secret-llm-key")
            assert dict(set_keys) == {JEV_ENV: "secret-jev-key", LLM_ENV: "secret-llm-key"}
            text = open(cfg, encoding="utf-8").read()
            assert "secret-jev-key" not in text and "secret-llm-key" not in text

            # 6) 自定义关系迁移：原样保留；旧 schema=1 也按旧配置迁移 + 备份。
            os.remove(bak)
            write_old({"schema": 1, "relationship": "大学室友", "context": 15})
            assert context_note() == "大学室友" and context() == 15
            save()
            assert old_load()["context_note"] == "大学室友"
            assert old_load()["schema"] == 2 and os.path.exists(bak)
            assert open(bak, encoding="utf-8").read() == json.dumps(
                {"schema": 1, "relationship": "大学室友", "context": 15}, ensure_ascii=False)

            # 6b) schema=2 但残留旧字段：也先备份再写干净 v2。
            os.remove(bak)
            write_old({"schema": 2, "persona": "p", "context_note": "n", "context": 20,
                       "style": "残留"})
            mixed_text = open(cfg, encoding="utf-8").read()
            save()
            assert open(bak, encoding="utf-8").read() == mixed_text
            assert "style" not in old_load() and old_load()["persona"] == "p"

            # 7) 坏文件不当机：按空配置处理，保存前留备份。
            os.remove(bak)
            with open(cfg, "w", encoding="utf-8") as f:
                f.write("{bad json")
            assert persona() == "" and context_note() == "" and context() == 20
            save()
            assert os.path.exists(bak) and old_load()["schema"] == 2

            # 8) 带 BOM 的 config.json 也要读得出来（PowerShell / 某些编辑器会写 BOM）。
            with open(cfg, "w", encoding="utf-8-sig") as f:
                json.dump({"schema": 2, "persona": "BOM 人设", "context_note": "BOM 备注",
                           "context": 20}, f, ensure_ascii=False)
            assert persona() == "BOM 人设" and context_note() == "BOM 备注" and context() == 20

            # 9) 数据边界：默认 hybrid；保存/重读 local_only；脏值失败关闭；ocr 永不出网。
            assert inference_mode() == "hybrid"
            save(inference_mode_text="local_only")
            assert inference_mode() == "local_only"
            assert old_load()["inference_mode"] == "local_only"
            assert data_boundary.get_mode() == data_boundary.MODE_LOCAL_ONLY
            save(inference_mode_text="bogus")  # 脏值 → 失败关闭
            assert inference_mode() == "local_only"
            assert old_load()["inference_mode"] == "local_only"
            save(inference_mode_text="hybrid", cloud_stages_list=["ocr", "intent"])
            assert inference_mode() == "hybrid" and cloud_stages() == ("intent",)
            assert old_load()["cloud_stages"] == ["intent"]
            assert data_boundary.get_mode() == data_boundary.MODE_HYBRID
            save()  # None = 保留现有
            assert inference_mode() == "hybrid" and cloud_stages() == ("intent",)
            data_boundary.reset_runtime_state()

    print("settings ok")
