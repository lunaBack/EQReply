# -*- coding: utf-8 -*-
"""父进程：只管界面。截图 + OCR 在 app/worker.py 的子进程里跑，队列里收新消息 →
冒出新的对方消息才调 engine → 悬浮窗给 3 条候选 → 人点「填入」。发送永远手动。静默期零调用。
上下文、结果、聊天记录都按会话名（子进程 OCR 头部标题得来）分开存，切会话不串味。

    pip install -r requirements.txt  # RapidOCR 3.x / PP-OCRv6 + numpy + windows-capture + PySide6
两个模型（判断 Jev / 起草语言模型）的来源和 key 在独立设置页填写，不用改代码。IDE 里直接 Run。
"""
import ctypes
import sys
import multiprocessing
import os
import queue
import threading
import time
import traceback
from collections import deque

instance = None
if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--preflight-check" in sys.argv:
        import json
        from app.windows_env import run_preflight

        result = run_preflight(
            require_exe=getattr(sys, "frozen", False),
            probe_ocr="--probe-ocr" in sys.argv,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["ok"] else 1)
    from app.instance import Instance
    _inst_name = os.environ.get("EQREPLY_INSTANCE_NAME") or (
        r"Local\EQReply.StartupTest" if "--startup-check" in sys.argv else None
    )
    instance = Instance(_inst_name)
    if not instance.primary:
        raise SystemExit(0)

from core import runtime, timing
from core import data_boundary
from app import settings, update, worker, chatapps
from app.capture import find_chat_hwnd
from app.fill import fill
from app.autoscroll import scroll_chat_up
from app.overlay import Overlay
from app.version import VERSION
from core import fast, guard, context_window
from core.contact_profiles import Profiles, scope as contact_scope
from core.questions import JUDGE_QUESTIONS, build_state
from core.jev_client import ask
from core import memory as memory_core
from core.voice import voice_profile
from core.reply_preferences import Preferences, AutoPreferences, scenario
from core.reply_samples import ReplySampleStore, normalize_contact_key
from core import semantic as semantic_core
from app.i18n import T

# {会话名: {history, result, rev, target, senders}}：每个会话各自的上下文、上次结果和版本号，互不串味
# history 里是 [(who, text, name)]，engine 只认 her/me，name 是群里的发言人（单聊/自己说的是 None）；
# v0.3 起 history 是 (who, text, name, archive_id)，重启时从 data/archive/ 恢复最近 HISTORY_MAX 条；
# 实际喂模型几条由设置里的「参考上下文」决定，更早的由长期记忆摘要 / 相关历史片段补。
chats = {}
state = {"area": None, "job": None, "hwnd": None, "chat": "",
         "backfill": False, "backfill_added": 0, "backfill_updated": 0,
         "backfill_titles": set(), "backfill_auto": False, "backfill_pages": 20,
         "backfill_page_done": 0, "backfill_scroll_at": 0.0,
         "backfill_snap_at": 0.0, "backfill_last_scroll_at": 0.0}
results = queue.Queue()
update_result = queue.Queue()  # 独立小队列，别跟 results 的 (kind, r, title, revision) 形状搅在一起
summary_result = queue.Queue()  # 长期记忆摘要在后台线程里生成，结果回主线程 log
summary_jobs = set()  # 正在后台更新摘要的会话名，防同一会话并发重复调用
review_result = queue.Queue()  # 存档 OCR 自动校对在后台线程里跑，结果回主线程 log
review_jobs = set()  # 正在校对的会话名；和 summary_jobs 互斥，先校对再重生成摘要
warm_jobs = set()  # 正在后台预热语义向量的会话名
memory_store = None
backfill_on = None  # multiprocessing.Event，父进程置位时 worker 改发整屏快照
HISTORY_MAX = 300
preferences = None  # 仅在用户打开偏好窗口时创建，启动时不读统计文件


def _sync_boundary():
    """把设置页里的推理模式 / 云端阶段同步到 core.data_boundary 的运行时状态。

    用 getattr 兜底：单测里 patch.multiple 出来的假 settings 没有这些属性时不炸。"""
    fn = getattr(settings, "sync_data_boundary", None)
    if callable(fn):
        return fn()
    mode_fn = getattr(settings, "inference_mode", None)
    if callable(mode_fn):
        stages_fn = getattr(settings, "cloud_stages", None)
        return data_boundary.set_mode(mode_fn(), cloud_stages=stages_fn() if callable(stages_fn) else None)
    return data_boundary.get_mode(), data_boundary.get_cloud_stages()


def get_memory():
    """长期记忆存储（data/archive/）：按会话 JSON，首次用时创建，测试可替换。"""
    global memory_store
    if memory_store is None:
        memory_store = memory_core.MemoryStore(settings.data_dir(), limit=settings.archive_limit())
    return memory_store


def chat_of(title):
    chat = chats.get(title)
    if chat is not None:
        return chat
    chat = {"history": deque(maxlen=HISTORY_MAX), "result": None, "rev": 0,
            "target": None, "senders": [], "need_merge": True}
    # 重启恢复：把上次存档里的最近消息读回来；第一次 OCR 批（可能是当前可见窗口重报）
    # 由 drain() 用 merge_initial 去重后再决定要不要追加。
    if settings.memory_enabled():
        try:
            data = get_memory().load(title)
            for m in data.get("messages", [])[-HISTORY_MAX:]:
                chat["history"].append((m.get("who"), m.get("text"), m.get("name"), int(m.get("id") or 0)))
            chat["group"] = chatapps.group_archive(data.get("messages", []))
        except Exception:
            traceback.print_exc()  # 存档坏了不能影响正常聊天
    chats[title] = chat
    return chat


def is_group(chat):
    return bool(chat.get("group") or chat.get("senders") or chat.get("target"))


def current_contact():
    title = ov.current_chat()
    app = state.get("app")
    if not title or not app or title != state.get("chat") or not chatapps.is_chat(title, app):
        return None
    chat = chat_of(title)
    return None if is_group(chat) else contact_scope(app, title, [], None, False)


def discard_profile_reply():
    job = state.get("job")
    if job and job.get("profile"):
        state["job"] = None
        ov.set_busy(False)
        ov.invalidate_replies()


def _profile_messages(active):
    # OCR 标题不是联系人 ID。仅用当前私聊这一轮采集，不从同名历史或补录取样。
    if not active or active.title != state.get("chat") or state.get("backfill"):
        return []
    return list(state.get("profile_live", ()))


def open_profiles():
    from app.contactwin import ContactDialog

    active = current_contact()
    epoch = state.get("contact_epoch", 0)
    profiles = Profiles(settings.data_dir())
    try:
        dialog = ContactDialog(
            profiles, active, ov.win,
            messages=_profile_messages(active),
            epoch_fn=lambda: state.get("contact_epoch", 0),
        )
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()
        if (state.get("job") or {}).get("profile_id") in dialog.changed:
            discard_profile_reply()
        if not dialog.chosen:
            return
        if not active or current_contact() != active or state.get("contact_epoch", 0) != epoch:
            ov.set_status("会话已切换，请重新确认画像", "warning")
            return
        fields = profiles.confirmed(active, dialog.chosen, expected=dialog.rows[dialog.chosen])
        # 用户只授权发送确认时可见的内容，编辑器打开期间文件被改动则重新选择。
        if not fields:
            ov.set_status("画像已变化，请重新确认", "warning")
            return
        refresh_analysis(profile=(active, dialog.chosen, fields))
    except (OSError, ValueError):
        ov.set_status("无法读取本地画像，未使用画像", "warning")


def fill_reply(text):
    if state["hwnd"] is None:  # 子进程重开过，hwnd 可能换了，用最新的
        raise RuntimeError(T("未找到聊天窗口，请确认已经打开"))
    if state["area"] is None:
        raise RuntimeError(T("输入区域尚不可用，请确认聊天窗口可见（不要最小化）"))
    if ov.current_chat() != state["chat"]:
        raise RuntimeError("会话已变化，请刷新")
    if ov.reply_recipient or is_group(chats.get(state["chat"], {})) or chatapps.group_title(state["chat"]):
        raise RuntimeError("仅支持私聊，请刷新")
    fill(state["hwnd"], state["area"], text)


def spawn_worker():
    """开一个采集子进程，它跟着 capture_on 走：置位=采集，清掉=暂停。"""
    p = multiprocessing.Process(target=worker.run,
                                args=(q, state["hwnd"], capture_on, debug_on, state.get("app"),
                                      backfill_on),
                                daemon=True)
    p.start()
    return p


def set_debug(on):
    """调试视图开关：开 → 开窗 + 置位（子进程这才开始送帧，一帧 2~3MB）；关 → 清掉 + 收窗。"""
    global dbg
    if not on:
        debug_on.clear()
        if dbg is not None:
            dbg.hide()
        return
    if dbg is None:
        from app.debugwin import DebugWindow

        dbg = DebugWindow(on_close=on_debug_closed)
    dbg.show()
    debug_on.set()


def on_debug_closed():
    """用户直接关了调试窗 = 把开关也关了，否则设置页显示开着但没窗。"""
    debug_on.clear()
    ov.set_debug_switch(False)
    settings.save(debug_view_on=False)


def on_language_changed():
    """主界面切换语言后，同步刷新已经打开过的调试窗。"""
    if dbg is not None:
        dbg.retranslate()


def on_toggle_capture(on):
    """标题栏开关。启动时没找到微信就没有子进程，这会儿再找一次，找到了才真开得起来。"""
    global child
    if not on:
        state["job"] = None
        ov.set_busy(False)
        capture_on.clear()
        if state.get("backfill"):
            stop_backfill()
        return
    if child is None:
        try:
            state["hwnd"], found = find_chat_hwnd()
            state["app"] = found.key
        except RuntimeError:
            ov.set_capture(False, "未找到聊天窗口，打开后再开启采集")
            return
        child = spawn_worker()
    capture_on.set()


def prepare_memory(title, msgs, reply_to=None, *, keep=None):
    """给一次分析准备长期记忆：读取已有摘要，限时检索旧消息，摘要由后台更新。
    所有网络/读盘失败都吞掉——记忆挂了也要能正常回复。"""
    if not settings.memory_enabled():
        return None
    _sync_boundary()
    try:
        store = get_memory()
    except Exception:
        return None
    query = [str(m[1]) for m in msgs[-2:]]
    hits = []
    try:
        # 只排除真正会随「最近原文」一起发出去的最近 context 条；
        # history 里更早但还没进摘要的消息仍然可以被检索到。
        window = list(msgs)[-max(1, keep or settings.context()):]
        recent_ids = []
        for m in window:
            if len(m) > 3:
                try:
                    recent_ids.append(int(m[3]))
                except (TypeError, ValueError):
                    pass
        if settings.semantic_enabled() and data_boundary.allows_cloud("retrieval"):
            pending = queue.Queue()
            def retrieve():
                try:
                    pending.put(semantic_core.hybrid_retrieve(
                        store, title, query, exclude_ids=recent_ids, top_k=settings.retrieval_top_k(),
                        provider=settings.draft_provider(), model=settings.embedding_model(),
                        base_url=settings.draft_base_url() or None, timeout=2.0))
                except Exception:
                    pending.put([])
            threading.Thread(target=retrieve, daemon=True).start()
            try:
                hits = pending.get(timeout=0.15)
            except queue.Empty:
                pass
        if not hits:
            hits = store.retrieve(title, query, exclude_ids=recent_ids, top_k=settings.retrieval_top_k())
    except Exception:
        hits = []
    try:
        vectors, floor = (semantic_core.cached_vectors(store, title, model=settings.embedding_model())
                          if settings.semantic_enabled() else ({}, 0.65))
    except Exception:
        vectors, floor = {}, 0.65
    try:
        if vectors:
            summary, relevant = store.reply_memory(title, query, hits, vectors=vectors, min_sim=floor)
        else:
            summary, relevant = store.reply_memory(title, query, hits)
    except Exception:
        summary, relevant = "", []
    try:
        voice = voice_profile(msgs, reply_to)
    except (ValueError, TypeError, IndexError, KeyError):
        voice = ""
    if not summary and not relevant and not voice:
        return None
    return {"summary": summary, "relevant": relevant, "voice": voice}


def preference_owner(title):
    app = state.get("app")
    if not title or not app or title != state.get("chat") or state.get("backfill"):
        return None
    chat = chats.get(title)
    if not chat or not chatapps.is_chat(title, app):
        return None
    return None if is_group(chat) else (app, title, "")


def pause_preferences():
    state["preference_epoch"] = state.get("preference_epoch", 0) + 1
    if preferences:
        preferences.pause()
    job = state.get("job")
    if job and job.get("style_hint"):
        state["job"] = None
        ov.set_busy(False)
        ov.invalidate_replies()
        if job["title"] in chats:
            chats[job["title"]]["result"] = None


def learn_live(title, chat, new, anchor, observed, prior, candidates):
    if (not anchor or len(new) != 1 or observed < runtime.pool.changed_at
            or not settings.auto_learn() or (preferences and preferences.active)
            or not chat["history"] or chat["history"][-1][:2] != ("me", new[0][2])):
        return False
    owner = preference_owner(title)
    if not owner or title != ov.current_chat():
        return False
    try:
        keep = context_window.choose(prior, owner[2] or None, settings.context())
        return AutoPreferences(settings.data_dir()).learn(owner, prior, anchor, new[0], keep, candidates)
    except (OSError, ValueError):
        return None


def get_reply_samples():
    """返回绑定到当前配置的个人回复样本库实例（默认关闭，不提前建目录或写盘）。"""
    return ReplySampleStore(
        settings.data_dir(),
        consent_provider=lambda: (settings.reply_samples_enabled(), settings.reply_samples_paused()),
    )


def collect_live_sample(title, chat, new, anchor, observed, prior):
    """仅在独立授权开启且未暂停时，从实时新私聊提取「对方消息 → 本人回复」样本。"""
    if not settings.reply_samples_enabled() or settings.reply_samples_paused():
        return False
    if (
        state.get("backfill")
        or not anchor
        or len(new) != 1
        or observed < runtime.pool.changed_at
        or not chat["history"]
        or chat["history"][-1][:2] != ("me", new[0][2])
    ):
        return False
    owner = preference_owner(title)
    if not owner or title != ov.current_chat():
        return False
    try:
        keep = context_window.choose(prior, owner[2] or None, settings.context())
        result = get_reply_samples().record_live(
            owner,
            prior,
            anchor,
            new[0],
            keep,
            is_backfill=bool(state.get("backfill")),
            consent_enabled=True,
            paused=False,
        )
        return bool(result.recorded)
    except (OSError, ValueError):
        return None


def request_sample_draft(owner, epoch):
    from PySide6.QtWidgets import QMessageBox
    from PySide6.QtCore import Qt
    from core import sample_retrieval as sr
    app, title, member = owner
    def valid():
        return (not member and epoch == state.get("contact_epoch", 0)
                and preference_owner(ov.current_chat()) == owner
                and settings.reply_samples_enabled() and not settings.reply_samples_paused())
    if not valid():
        return
    chat = chat_of(title)
    revision = chat["rev"]
    msgs = list(chat["history"])
    last = max((i for i, m in enumerate(msgs) if m[0] == "her"), default=-1)
    if last < 0:
        return
    msgs = msgs[:last + 1]
    keep = context_window.choose(msgs, None, settings.context())
    scene = scenario(msgs, None, keep)
    disclosure = sr.build_outbound_disclosure(
        settings.draft_provider(), model=settings.draft_model(), base_url=settings.draft_base_url(),
        app=app, contact_key=title, scene=scene)
    ask = QMessageBox(ov.win)
    ask.setTextFormat(Qt.PlainText)
    ask.setWindowTitle("仅本次参考样本")
    ask.setText(f"当前会话：{title}\n{disclosure.scope_summary}\n同名会话可能混用。是否允许本次起草使用原句？")
    ask.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
    ask.setDefaultButton(QMessageBox.Cancel)
    if ask.exec() != QMessageBox.Yes or not valid() or chat["rev"] != revision:
        return
    ov._back_home()
    start_analyze(title, msgs, sample_request=(app, scene, sr.confirm_outbound_consent(disclosure)))


def sample_hint(job, provider, model, base):
    from core import sample_retrieval as sr
    app, scene, consent = job["sample_request"]
    retriever = sr.SampleRetriever(get_reply_samples(), config=sr.RetrievalConfig(allow_when_paused=False))
    try:
        result = retriever.retrieve(app=app, contact_key=job["title"], scene=scene,
                                    messages=job["msgs"], keep=job["keep"], provider=provider,
                                    model=model, base_url=base, outbound_consent=consent)
        return "" if result.fallback_used else sr.build_sample_prompt_block(result.samples)
    finally:
        retriever.close()


def open_reply_samples():
    from app.samplewin import ReplySampleDialog
    epoch = state.get("contact_epoch", 0)

    owner = preference_owner(ov.current_chat())
    store = ReplySampleStore(
        settings.data_dir(),
        enabled=settings.reply_samples_enabled(),
        paused=settings.reply_samples_paused(),
    )
    dialog = ReplySampleDialog(
        store,
        ov.win,
        on_consent_change=lambda enabled, paused: settings.save(
            reply_samples_enabled_on=enabled,
            reply_samples_paused_on=paused,
        ),
        initial_app=owner[0] if owner else "",
        initial_contact_key=normalize_contact_key(owner[0], owner[1]) if owner else "",
    )
    try:
        if dialog.exec() == 1 and owner:
            request_sample_draft(owner, epoch)
    finally:
        dialog.deleteLater()


def open_preferences():
    from app.preferencewin import PreferenceDialog

    global preferences
    if preferences is None:
        preferences = Preferences(settings.data_dir())
    title = ov.current_chat()
    owner = preference_owner(title)
    chat = chats.get(title, {})
    revision, epoch = chat.get("rev"), state.get("preference_epoch", 0)
    history = list(chat.get("history", []))
    member = (owner[2] or None) if owner else None
    kind = scenario(history, member, context_window.choose(history, member, settings.context())) if owner else ""

    def valid():
        return (owner and owner == preference_owner(ov.current_chat())
                and state.get("preference_epoch", 0) == epoch and chats.get(title) is chat
                and chat.get("rev") == revision)

    choices, action = ov.preference_choices() if owner else ([], None)
    dialog = PreferenceDialog(preferences, owner, kind, choices, action, valid, ov.win,
                              automatic=AutoPreferences(settings.data_dir()), enabled=settings.auto_learn())
    try:
        dialog.exec()
    finally:
        dialog.deleteLater()
    if not valid() or not preferences.active:
        pause_preferences()


def maybe_summarize(title):
    """消息一多就自动更新长期记忆，不再等「对方新消息触发分析」才做。

    攒够 summary_every（默认 20）条未摘要消息就起后台线程；同一会话只跑一个任务；
    一次最多跑 6 块（每块最多 60 条），还没摘要完会在 tick 里继续排。补录期间先不跑，
    等结束补录后统一生成，避免边滚边把半截记录写进摘要。
    """
    if state.get("backfill") or not title or title in summary_jobs or title in review_jobs:
        return
    _sync_boundary()
    if not data_boundary.allows_cloud("summarization"):
        return  # 纯本地：摘要不出网
    if not settings.memory_enabled() or not settings.has_llm_key():
        return
    try:
        store = get_memory()
        every = settings.summary_every()
        if len(store.unsummarized(title)) < every:
            return
    except Exception:
        return
    summary_jobs.add(title)

    def work():
        chunks = 0
        try:
            while chunks < 6:
                before = len(store.unsummarized(title))
                if before < every:
                    break
                memory_core.ensure_summary(
                    store, title, provider=settings.draft_provider(),
                    model=settings.draft_model() or None,
                    base_url=settings.draft_base_url() or None,
                    thinking=settings.thinking(), every=every, timeout=90,
                    max_chunks=1,
                )
                if len(store.unsummarized(title)) >= before:
                    break
                chunks += 1
            summary_result.put(("ok", title, chunks))
        except Exception as e:
            summary_result.put(("err", title, str(e)[:160]))
        finally:
            summary_jobs.discard(title)
            try:
                if chunks == 6 and len(store.unsummarized(title)) >= every:
                    summary_result.put(("more", title, 0))
            except Exception:
                pass

    threading.Thread(target=work, daemon=True).start()


def maybe_proofread(title, force=False):
    """补录结束后自动校对存档：用当前起草模型修正 OCR 错字/残片，再让摘要重生成。
    force=True 校对整份存档（每次补录结束）；force=False 只校对补录新收/有新旧候选的条目。
    返回是否真的起了后台任务。"""
    if state.get("backfill") or not title or title in review_jobs or title in summary_jobs:
        return False
    _sync_boundary()
    if not data_boundary.allows_cloud("proofreading"):
        return False  # 纯本地：校对不出网
    if not settings.memory_enabled() or not settings.has_llm_key():
        return False
    try:
        store = get_memory()
        data = store.load(title)
        msgs = data.get("messages", [])
        if force:
            has = bool(msgs)
        else:
            has = any(m.get("needs_proofread") for m in msgs)
        if not has:
            return False
    except Exception:
        return False
    review_jobs.add(title)

    def work():
        info = {"checked": 0, "changed": 0, "deleted": 0}
        try:
            info = memory_core.proofread_archive(
                store, title, provider=settings.draft_provider(),
                model=settings.draft_model() or None,
                base_url=settings.draft_base_url() or None,
                thinking=settings.thinking(), timeout=90, force=force,
            )
            review_result.put(("ok", title, info))
        except Exception as e:
            review_result.put(("err", title, str(e)[:160]))
        finally:
            review_jobs.discard(title)
            warm_semantics_bg(title)  # 校对改了文本后，按新文本补向量（后台，不拦摘要/回复）
            try:
                maybe_summarize(title)  # 校对改了字/删了残片时 summary 已被清空，会重新生成
            except Exception:
                traceback.print_exc()

    threading.Thread(target=work, daemon=True).start()
    return True


def warm_semantics_bg(title):
    """后台预热语义检索缓存；失败静默（真正查询时还会再试并回退关键词）。"""
    if not title or title in warm_jobs:
        return False
    _sync_boundary()
    if not data_boundary.allows_cloud("retrieval"):
        return False  # 纯本地：语义向量不出网
    if not settings.memory_enabled() or not settings.semantic_enabled():
        return False
    if not settings.has_llm_key():
        return False
    try:
        store = get_memory()
        if not store.load(title).get("messages"):
            return False
    except Exception:
        return False
    warm_jobs.add(title)

    def work():
        try:
            semantic_core.warm_cache(
                store, title, provider=settings.draft_provider(),
                model=settings.embedding_model(),
                base_url=settings.draft_base_url() or None, timeout=60.0,
            )
        except Exception:
            pass  # 语义检索有回退，预热失败不打扰
        finally:
            warm_jobs.discard(title)

    threading.Thread(target=work, daemon=True).start()
    return True


draft_slots = threading.BoundedSemaphore(3)
judge_slots = threading.BoundedSemaphore(2)


def insight_bg(job, memory):
    if not judge_slots.acquire(blocking=False):
        return
    try:
        _sync_boundary()
        if not data_boundary.allows_cloud("intent"):
            # 纯本地：判断不出网，走本地启发式，绝不调用 ask()
            info = data_boundary.local_classify_intent(
                guard.focus(job["msgs"], job["target"]),
                context_note=settings.context_note(), keep=job["keep"],
                reply_to=job["target"])
            results.put((job, "insight", info.get("answers") or {}))
            return
        context = build_state(guard.focus(job["msgs"],job["target"]), context_note=settings.context_note(), keep=job["keep"],
                              reply_to=job["target"], memory={"summary":(memory or {}).get("summary")})
        info = ask(context, dict(JUDGE_QUESTIONS), timeout=4, provider=settings.jev_provider(),
                   model=settings.jev_model() or None)
        results.put((job, "insight", info.get("answers") or {}))
    except Exception:
        pass
    finally:
        judge_slots.release()


def analyze_bg(job):
    if state["job"] is not job:
        return
    _sync_boundary()
    if not draft_slots.acquire(timeout=0.3):
        results.put((job, "error", "模型繁忙"))
        return
    trace = job.setdefault("trace", timing.Trace(time.monotonic()))
    token = timing.current.set(trace)
    try:
        trace.preparation = time.monotonic()
        msgs, target = job["msgs"], job["target"]
        if target:
            memory = {"voice":voice_profile(guard.focus(msgs,target),target)} if settings.memory_enabled() else None
        else:
            memory = prepare_memory(job["title"], msgs, target, keep=job["keep"])
        trace.prepared = time.monotonic()
        if state["job"] is not job or job.get("epoch",runtime.pool.epoch) != runtime.pool.epoch:
            return
        if (job.get("style_hint") and preferences and preferences.active
                and job["style_activation"] is preferences.activation):
            memory = dict(memory or {}, voice=job["style_hint"])
        if job.get("auto_hint") and settings.auto_learn():
            memory = dict(memory or {}, voice=job["auto_hint"])
        if settings.has_jev_key() or not data_boundary.allows_cloud("intent"):
            threading.Thread(target=insight_bg, args=(job,memory), daemon=True).start()
        if job.get("profile"):
            memory = dict(memory or {}, contact=job["profile"])
        provider, model, base = settings.draft_provider(), settings.draft_model(), settings.draft_base_url()
        spec = fast.draft.DRAFT_PROVIDERS.get(provider)
        if spec:
            job["route"] = (base or spec.base or "", model or spec.default)
        if job.get("sample_request") and not target:
            block = sample_hint(job, provider, model, base)
            if block and state["job"] is job:
                memory = dict(memory or {}, sample_block=block)
        reply = fast.live(msgs, settings.persona(), deadline=job["deadline"],
                              stale=lambda: state["job"] is not job or job.get("expired", False) or job.get("epoch",runtime.pool.epoch) != runtime.pool.epoch,
                              publish=lambda v: results.put((job, "preview", v)),
                              provider=provider, model=model, base_url=base, effort=settings.draft_effort(),
                              keep=job["keep"], note=settings.context_note(), target=target,
                              memory=memory)
        results.put((job, "reply", reply))
    except Exception as exc:
        results.put((job, "error", runtime.message(exc)))
    finally:
        timing.current.reset(token)
        draft_slots.release()


def process_replies():
    job = state["job"]
    if job and job.get("epoch",runtime.pool.epoch) != runtime.pool.epoch:
        state["job"] = job = None
        ov.set_busy(False)
        ov.invalidate_replies()
    if job and job.get("style_hint") and (not preferences or job["style_activation"] is not preferences.activation):
        state["job"] = job = None
        ov.set_busy(False)
        ov.invalidate_replies()
    if job and (state["backfill"] or chat_of(job["title"])["rev"] != job["rev"]):
        state["job"] = job = None
        ov.set_busy(False)
    if (job and job.get("running") and time.monotonic() >= job["deadline"]):
        job["running"] = False
        job["expired"] = True
        job["error"] = "模型响应超时"
        if job.get("shown") and job["title"] == ov.current_chat():
            ov.set_status("模型响应超时，已保留当前建议", "warning")
    while not results.empty():
        origin, kind, value = results.get_nowait()
        if not job or job is not origin or job.get("expired"):
            continue
        if kind in ("reply","error"):
            job["running"] = False
        title = job["title"]
        if kind == "preview":
            if not job.get("shown"):
                job["preview"] = value
                if title == ov.current_chat():
                    if job.get("trace"):
                        job["trace"].preview = time.monotonic()
                    ov.preview_reply(value["best_reply"])
            continue
        if kind == "insight":
            job["answers"] = value
            if job.get("shown"):
                job["shown"]["answers"] = value
                if title == ov.current_chat():
                    ov.update_insight(job["shown"])
            continue
        if kind == "reply" and value.get("source") == "local_only":
            value.setdefault("reason", "纯本地模式（未连接云端）")
        elif kind == "reply" and len(value.get("local", [])) == 3 and value.get("rejected"):
            value["reason"] = "原回复未通过检查"
        elif kind == "reply" and len(value.get("local", [])) == 3:
            kind, value = "error", "模型未返回有效回复"
        if kind == "error":
            job["error"] = value
            if job.get("shown") and title == ov.current_chat():
                ov.set_status(value+"，已保留当前建议", "warning")
            continue
        value["answers"] = job["answers"]
        # 昵称相同不代表身份相同，带画像的结果只展示一次，不按标题复用。
        late = bool(job.get("shown"))
        if not late:
            chat_of(title)["result"] = None if job.get("profile") else value
            job["shown"] = value
        if title == ov.current_chat():
            if not late:
                ov.show(value)
            elif len(value.get("local", [])) < 3:
                ov.offer_late(value)
        else:
            ov.set_busy(False)
    if job and not job.get("shown") and job.get("error"):
        title = job["title"]
        value = job.get("preview") or fast.finish(job["msgs"], job["target"], keep=job["keep"])
        value["answers"] = job["answers"]
        value["reason"] = job["error"]
        job["shown"] = value
        chat_of(title)["result"] = None if job.get("profile") else value
        if title == ov.current_chat():
            ov.show(value)
        else:
            ov.set_busy(False)
    if job and job.get("shown") and job.get("route") and job["trace"].finished is None:
        job["trace"].finish(job["route"])
    if job and (job.get("style_hint") or job.get("auto_hint")):
        # 同名标题可能再次出现，使用偏好起草的结果不按标题缓存。
        chat_of(job["title"])["result"] = None


def check_update_bg():
    """启动时后台查一次新版本，跟 analyze_bg 一个套路：网络调用在线程里，UI 只在 tick() 里动。"""
    _sync_boundary()
    if data_boundary.get_mode() == data_boundary.MODE_LOCAL_ONLY:
        return  # 纯本地：版本检查不出网
    r = update.check_latest(VERSION)
    if r:
        update_result.put(r)


def start_analyze(title, msgs, *, profile=None, capture=None, sample_request=None):
    if state.get("backfill"):
        return  # 补录历史期间不触发模型，避免把旧消息当新消息回复
    _sync_boundary()
    if not settings.has_llm_key() and data_boundary.allows_cloud("drafting"):
        state["job"] = None
        ov.set_busy(False)
        ov.set_status(lambda name=settings.draft_provider_name():
                      f"{T('起草来源 ')}{name}{T(' 没填密钥，去设置里补上')}", "warning")
        return
    target = None
    if (chatapps.group_title(title) or is_group(chats.get(title, {}))
            or any(m[0] == "her" and len(m) > 2 and m[2] for m in msgs)):
        state["job"] = None
        chat_of(title)["result"] = None
        ov.set_busy(False)
        ov.invalidate_replies()
        ov.set_status("当前版本仅支持私聊", "warning")
        return
    runtime.pool.prioritize()
    trace = timing.Trace(*capture) if capture else timing.Trace(time.monotonic())
    job = dict(trace=trace, running=True, epoch=runtime.pool.epoch, title=title, msgs=msgs, rev=chat_of(title)["rev"], target=target,
               keep=context_window.choose(msgs, target, settings.context()),
               deadline=time.monotonic()+fast.BUDGET, answers={})
    if profile:
        owner, uid, fields = profile
        if owner != current_contact() or owner.title != title or owner.member != (target or ""):
            ov.set_status("回复对象已变化，请重新确认画像", "warning")
            return
        job.update(profile=fields, profile_id=uid)
        chat_of(title)["result"] = None
    if sample_request:
        job["sample_request"] = sample_request
    state["job"] = job
    if preferences and preferences.active and not job.get("profile"):
        owner = preference_owner(title)
        if owner == preferences.active and owner[2] == (target or ""):
            job["style_activation"] = preferences.activation
            job["style_hint"] = preferences.hint(owner, scenario(msgs, target, job["keep"]))
    elif not profile and settings.auto_learn() is True:
        owner = preference_owner(title)
        if owner and owner[2] == (target or "") and (not target or msgs[-1][2] == target):
            kind = scenario(msgs, target, job["keep"])
            job["auto_hint"] = AutoPreferences(settings.data_dir()).suggestion(owner, kind)
    ov.set_busy(True)
    count = min(len(guard.focus(msgs, target)), job["keep"])
    ov.set_status(lambda: T("参考最近 {count} 条，正在生成…").format(count=count), "busy")
    def begin():
        if state["job"] is job:
            threading.Thread(target=analyze_bg, args=(job,), daemon=True).start()
    ov.after(100,begin)


def refresh_analysis(*, profile=None):
    """主界面「刷新」：用当前会话记录重新生成回复建议，不发送任何消息。
    只认到对方最后一句为止（如果最新一条是自己刚回的，就把后面的自己消息裁掉，
    重新给那条对方消息生成回复）；只处理最新请求。"""
    title = ov.current_chat() or state.get("chat") or ""
    if state.get("backfill"):
        ov.set_status("正在补录历史，先结束补录再刷新", "warning")
        return
    if not title:
        ov.set_status("还没识别到会话，先打开一个聊天窗口", "warning")
        return
    msgs = list(chat_of(title)["history"])
    last_her = max((i for i, m in enumerate(msgs) if m[0] == "her"), default=-1)
    if last_her < 0:
        ov.set_status("当前会话还没有对方的消息，等对方发消息后再试", "warning")
        return
    msgs = msgs[:last_her + 1]
    start_analyze(title, msgs, profile=profile)


def start_rebuild(title, messages, done):
    _sync_boundary()
    if not data_boundary.allows_cloud("summarization"):
        raise RuntimeError("当前为纯本地模式，已禁用云端摘要重建。")
    if chatapps.group_title(title) or chatapps.group_archive(messages or []):
        raise RuntimeError("当前版本仅支持私聊")
    if not settings.memory_enabled() or not settings.has_llm_key():
        raise RuntimeError("请先启用长期记忆并配置起草模型。")
    if state.get("backfill") or title in summary_jobs or title in review_jobs:
        raise RuntimeError("正在补录或整理这段存档，请稍后重试。")
    store = get_memory()
    if not messages or store.load(title)["messages"] != messages:
        raise RuntimeError("存档已变化，请刷新后重试。")
    revision = store.summary_revision(title)
    options = dict(provider=settings.draft_provider(), model=settings.draft_model() or None,
                   base_url=settings.draft_base_url() or None, thinking=settings.thinking())
    summary_jobs.add(title)

    def cancelled():
        return revision != store.summary_revision(title) or not settings.memory_enabled()

    def work():
        try:
            text = memory_core.rebuild_summary(messages, cancelled=cancelled, **options)
        except Exception:
            text = None
        summary_result.put(("rebuild", title, (text, messages, cancelled, done)))

    threading.Thread(target=work, daemon=True).start()


def finish_rebuild(title, info):
    text, messages, cancelled, done = info
    store = get_memory()
    status = "重建失败，未替换摘要。请检查模型设置或稍后重试。"
    try:
        with store.write_lock:
            if cancelled() or store.load(title)["messages"][:len(messages)] != messages:
                status = "存档或设置已变化，未替换摘要。"
            elif text is not None:
                store.set_summary(title, text, included_ids=[m["id"] for m in messages], rebuild=True)
                status = "摘要已重建"
    except (OSError, ValueError, KeyError):
        status = "保存失败，未替换摘要。"
    finally:
        summary_jobs.discard(title)
        done(title, status)


def delete_archive(title, count):
    if not title:
        raise RuntimeError("请先选择会话。")
    if state.get("backfill") and state.get("chat") == title:
        raise RuntimeError("请先结束该会话的历史补录，再删除存档。")
    store = get_memory()
    with store.write_lock:
        if len(store.load(title)["messages"]) != count:
            raise RuntimeError("消息条数有变化，请核对后重新删除。")
        runtime.pool.invalidate()
        semantic_core.clear_cache(store, title)
        if not store.clear(title):
            raise RuntimeError("存档不存在或无法删除，请刷新后重试。")
    if (state.get("job") or {}).get("title") == title:
        state["job"] = None
        ov.set_busy(False)
    state.get("backfill_titles", set()).discard(title)
    if title == state.get("chat"):
        state["profile_live"] = deque(maxlen=HISTORY_MAX)
        state["contact_epoch"] = state.get("contact_epoch", 0) + 1
        pause_preferences()
    chats.pop(title, None)
    ov.forget_chat(title)


def clear_archive():
    """设置页「清空聊天存档」：删掉 data/archive 下的全部会话存档，并清掉内存里的历史。
    只影响本地记忆，不动微信、不发消息；返回删掉的会话文件数。"""
    runtime.pool.invalidate()
    store = get_memory()
    try:
        with store.write_lock:
            semantic_core.clear_cache(store)
            return store.clear()
    finally:
        state["profile_live"] = deque(maxlen=HISTORY_MAX)
        # 部分文件已删除时也要作废旧任务和界面快照，错误交给设置页提示。
        state["contact_epoch"] = state.get("contact_epoch", 0) + 1
        state["job"] = None
        pause_preferences()
        state.get("backfill_titles", set()).clear()
        for title in list(chats):
            chats.pop(title)
            ov.forget_chat(title)
        ov.set_busy(False)
        ov.invalidate_replies()


def start_backfill():
    """进入历史补录模式：worker 改成每屏发整屏快照（旧→新），main 合并进存档；
    主线程定时向上发滚轮，每识别完一页再翻下一页（默认 20 页，设置里可改）。
    期间不触发 Jev/起草，作废在跑的分析，避免把旧消息当成新消息去回复。"""
    if state.get("backfill"):
        return True
    if not settings.memory_enabled():
        ov.set_status("请先开启长期记忆再补录历史", "warning")
        return False
    if not state.get("chat") or not capture_on.is_set() or child is None:
        ov.set_status("先开启采集并打开聊天窗口，再开始补录历史", "warning")
        return False
    state["backfill"] = True
    state["backfill_added"] = 0
    state["backfill_updated"] = 0
    state["backfill_titles"] = set()
    pages = settings.backfill_pages()
    state["backfill_pages"] = pages
    state["backfill_page_done"] = 0
    state["backfill_auto"] = True
    state["backfill_scroll_at"] = time.time() + 1.8
    state["backfill_snap_at"] = 0.0
    state["backfill_last_scroll_at"] = 0.0
    state["job"] = None
    for c in chats.values():
        c["rev"] += 1
    if backfill_on is not None:
        backfill_on.set()
    ov.set_busy(False)
    ov.set_backfill(True)
    ov.set_status(f"自动补录中：共 {pages} 页，每页识别完自动向上翻；可点「结束补录」提前停", "busy")
    ov.log(f"自动补录开始：自动向上翻 {pages} 页（每页识别完再翻）")
    return True


def stop_backfill(auto=False):
    if not state.get("backfill"):
        return
    state["backfill"] = False
    state["backfill_auto"] = False
    if backfill_on is not None:
        backfill_on.clear()
    ov.set_backfill(False)
    added = int(state.get("backfill_added") or 0)
    updated = int(state.get("backfill_updated") or 0)
    pages = int(state.get("backfill_pages") or 0)
    done = int(state.get("backfill_page_done") or 0)
    if auto:
        ov.set_status(f"自动补录完成（{done}/{pages} 页）：新存入 {added} 条。正在校对存档并更新摘要…", "success")
        ov.log(f"自动补录完成：翻 {done}/{pages} 页，新增 {added} 条")
    else:
        ov.set_status(T("补录结束：本次新存入 {count} 条。滚回聊天最底部后，新消息会继续分析").format(count=added), "success")
        ov.log(T("历史补录结束：新增 {count} 条").format(count=added))
    if updated:
        ov.log(f"补录同时校正了 {updated} 处时间/文字")
    changed_titles = set(state.get("backfill_titles") or [])
    for title in list(chats):
        # 补录碰过的会话先让模型对照新旧 OCR 校对，再重生成摘要；没碰过的照常检查摘要
        if title in changed_titles:
            started = maybe_proofread(title, force=True)
            if not started:
                warm_semantics_bg(title)
                maybe_summarize(title)
        else:
            maybe_summarize(title)


def set_backfill(on):
    if on:
        start_backfill()
    else:
        stop_backfill()


def drain():
    """把子进程队列里攒的东西全收掉。"""
    global child
    while True:
        try:
            msg = q.get_nowait()
        except queue.Empty:
            return
        kind = msg[0]
        if kind in ("lines", "backfill") and msg[1] != state["chat"]:
            continue
        blocked = kind in ("chat", "lines", "backfill") and (
            not chatapps.is_chat(msg[1], state.get("app", "wechat"))
            or is_group(chat_of(msg[1]))
            or (kind != "chat" and any(w == "her" and n for w, n, *_ in msg[2])))
        if kind == "nonchat" or blocked:
            state.update(chat="", area=None, job=None, profile_live=(),
                         contact_epoch=state.get("contact_epoch", 0) + 1)
            pause_preferences()
            if state.get("backfill"):
                stop_backfill()
            ov.leave_chat()
            continue
        if kind == "area":  # 只是窗口挪了位置，坐标跟着更新，别的什么都不用动
            state["area"] = msg[1]
            continue
        if kind == "chat":  # 微信切了会话，界面跟过去（用户正浏览别的会话时也跟，微信是准的）
            state["contact_epoch"] = state.get("contact_epoch", 0) + 1
            state["job"] = None
            ov.invalidate_replies()
            ov.set_busy(False)
            state["chat"] = msg[1]
            state["profile_live"] = deque(maxlen=HISTORY_MAX)
            pause_preferences()
            ov.set_chat(msg[1])
            continue
        if kind == "debug":  # 调试视图的一帧；窗口不在就直接丢掉
            if dbg is not None:
                dbg.show_packet(msg[1])
            continue
        if kind == "status":  # 单帧识别失败/报错，提示一下就好，别把正在跑的分析和已知坐标清掉
            ov.set_status(msg[1], "warning")
            ov.log(msg[1])
            continue
        if kind == "paused":  # 子进程确认已暂停
            ov.set_capture(False)
            continue
        if kind == "resumed":  # 子进程重新开始采集
            ov.set_capture(True)
            continue
        if kind == "dead":  # 采集彻底停了（微信关了之类），这才是真的要清状态
            pause_preferences()
            state["area"] = None
            if state.get("backfill"):
                state["backfill"] = False
                if backfill_on is not None:
                    backfill_on.clear()
                ov.set_backfill(False)
            for c in chats.values():  # 在跑的分析作废，回来的结果不再往界面上贴
                c["rev"] += 1
            state["job"] = None
            ov.invalidate_replies()
            ov.set_busy(False)
            ov.set_capture(False, msg[1])
            ov.log(msg[1])
            if child is not None:  # 子进程已经不干活了，收掉引用，下次打开开关重开一个
                child.terminate()
                child.join()
                child = None
            continue
        if kind == "backfill":  # 补录模式的一屏可见消息（旧→新）；只合并存档，不触发模型
            _, title, snap, area = msg
            state["area"] = area
            if not state.get("backfill"):
                continue
            if not settings.memory_enabled():
                stop_backfill()
                continue
            try:
                batch = []
                for item in snap:
                    if len(item) >= 4:
                        who, name, text, ts = item[:4]
                    else:
                        who, name, text = item[:3]
                        ts = None
                    batch.append((who, text, name, ts))
                store = get_memory()
                result = store.merge_backfill(title, batch)
                added = int(result.get("added") or 0)
                updated = int(result.get("updated") or 0)
                # 只要这一屏处理过，结束时就让模型校对/重生成摘要（哪怕这次没新增，
                # 也可能是重新滚动来修正旧存档）
                state.setdefault("backfill_titles", set()).add(title)
                if added or updated:
                    chat = chat_of(title)
                    chat["need_merge"] = False
                    data = store.load(title)
                    chat["history"] = deque(
                        ((m.get("who"), m.get("text"), m.get("name"), int(m.get("id") or 0))
                         for m in data.get("messages", [])[-HISTORY_MAX:]),
                        maxlen=HISTORY_MAX,
                    )
                    state["backfill_added"] = int(state.get("backfill_added") or 0) + added
                    state["backfill_updated"] = int(state.get("backfill_updated") or 0) + updated
                    if updated:
                        ov.set_status(f"历史补录中：已新存入 {state['backfill_added']} 条，校正 {state['backfill_updated']} 处，继续向上滚…", "busy")
                    else:
                        ov.set_status(T("历史补录中：已新存入 {count} 条，继续向上滚…").format(
                            count=state["backfill_added"]), "busy")
                    if added:
                        ov.log(T("补录 +{count} 条（{chat}）").format(count=added, chat=title))
                    if updated:
                        ov.log(f"补录校正 {updated} 处（{title}）")
                if state.get("backfill_auto"):
                    # 这一页已经 OCR + 合并完，稍等界面稳定后自动翻下一页
                    now = time.time()
                    state["backfill_snap_at"] = now
                    state["backfill_scroll_at"] = now + 0.9
            except Exception:
                traceback.print_exc()
                ov.set_status("补录时存档失败，请检查 data/archive 是否可写", "warning")
            continue
        _, title, new, area = msg[:4]
        anchor, observed = msg[4:6] if len(msg) >= 6 else (None, 0)
        state["area"] = area
        chat = chat_of(title)
        prior = list(chat["history"]) if anchor else []
        previous_job = state.get("job") or {}
        shown = previous_job.get("shown") or {}
        candidates = shown.get("candidates", []) if previous_job.get("title") == title else []
        chat["result"] = None
        chat["rev"] += 1  # 这个会话有新消息了，它在跑的分析作废
        if title == ov.current_chat():  # 看的是别的会话就别把人家的候选划掉
            ov.invalidate_replies()
        # v0.3 长期记忆：先存档；重启后的第一批用 merge_initial 和存档尾部对齐，避免重复。
        # 注意 worker 的 new 是 (who, name, text, chat_time)，MemoryStore 统一吃 (who, text, name, chat_time)。
        mem_batch = []
        for item in new:
            if len(item) >= 4:
                who, name, text, ts = item[:4]
            else:
                who, name, text = item[:3]
                ts = None
            mem_batch.append((who, text, name, ts))
        old_batch = False
        old_batch_changed = False
        if settings.memory_enabled():
            try:
                store = get_memory()
                data = store.load(title)
                max_ts = max((str(m.get("observed_at") or "")
                              for m in data.get("messages", [])
                              if m.get("time_source") == "timeline"), default="")
                batch_ts = [str(item[3]) for item in new
                            if len(item) > 3 and item[3]]
                # 这一批的最新时间比存档最新时间还早 → 用户往上滚翻出了旧消息；
                # 即使这是重启后的第一批（need_merge），也应走补录合并而不是当新消息追加。
                old_batch = bool(max_ts and batch_ts and max(batch_ts) < max_ts)
                if chat.get("need_merge") and not old_batch:
                    store.merge_initial(title, mem_batch)
                    chat["need_merge"] = False
                    data = store.load(title)
                    chat["history"] = deque(
                        ((m.get("who"), m.get("text"), m.get("name"), int(m.get("id") or 0))
                         for m in data.get("messages", [])[-HISTORY_MAX:]),
                        maxlen=HISTORY_MAX,
                    )
                elif old_batch:
                    # 用户往上滚翻出了更早的消息（没有走补录按钮）：按补录合并进正确位置，
                    # 不能当新消息追加到末尾，更不能触发回复。
                    res = store.merge_backfill(title, mem_batch)
                    old_batch_changed = bool(res.get("added") or res.get("updated"))
                    chat["need_merge"] = False
                    data = store.load(title)
                    chat["history"] = deque(
                        ((m.get("who"), m.get("text"), m.get("name"), int(m.get("id") or 0))
                         for m in data.get("messages", [])[-HISTORY_MAX:]),
                        maxlen=HISTORY_MAX,
                    )
                else:
                    for m in store.append_live(title, mem_batch):
                        chat["history"].append((m.get("who"), m.get("text"), m.get("name"),
                                                int(m.get("id") or 0)))
            except Exception:
                traceback.print_exc()
                chat["need_merge"] = False
                for item in new:
                    who, name, text = item[0], item[1], item[2]
                    chat["history"].append((who, text, name))
        else:
            chat["need_merge"] = False
            for item in new:
                who, name, text = item[0], item[1], item[2]
                chat["history"].append((who, text, name))
        for item in new:
            who, name, text = item[0], item[1], item[2]
            ts = item[3] if len(item) > 3 else None
            if not old_batch and isinstance(state.get("profile_live"), deque):
                state["profile_live"].append((who, text, name, None, ts))
            ov.log_message(who, text, name, timestamp=(ts[5:16] if ts else None), chat=title)
        started_review = maybe_proofread(title) if old_batch_changed else False
        if not started_review:
            if old_batch_changed:
                warm_semantics_bg(title)
            maybe_summarize(title)  # 攒够阈值就后台生成，不依赖这一条是否触发分析
        if state.get("backfill") or old_batch:  # 补录/回滚旧消息：只存档，不触发回复
            state["job"] = None
            ov.set_busy(False)
            continue
        learned = False
        sampled = False
        if anchor and not old_batch_changed:
            learned = learn_live(title, chat, new, anchor, observed, prior, candidates)
            sampled = collect_live_sample(title, chat, new, anchor, observed, prior)
        if new[-1][0] == "her":  # 只有对方最新说话才值得分析
            msgs = list(chat["history"])
            start_analyze(title, msgs, capture=msg[6:8] or None)
        else:
            state["job"] = None
            ov.set_busy(False)
            if learned is None:
                ov.set_status("自动学习未保存，请检查本地偏好文件", "warning")
            elif sampled is None:
                ov.set_status("个人回复样本未保存，请检查本地样本库文件", "warning")
            else:
                ov.set_status("已学习本次回复风格" if learned else "你已回复，等待对方的新消息")


def _auto_scroll_tick():
    """自动补录的节拍器：每页 OCR 合并完 → 等 0.9s → 发一次向上滚轮 → 等下一帧。"""
    if not state.get("backfill") or not state.get("backfill_auto"):
        return
    now = time.time()
    if now < float(state.get("backfill_scroll_at") or 0):
        return
    pages = int(state.get("backfill_pages") or 0)
    done = int(state.get("backfill_page_done") or 0)
    if done >= pages:
        last_scroll = float(state.get("backfill_last_scroll_at") or 0)
        snap_at = float(state.get("backfill_snap_at") or 0)
        # 最后一页要等它真的识别/合并回来再收尾；如果滚到顶没有新帧，4 秒后也收
        if snap_at >= last_scroll or now - last_scroll >= 4.0:
            stop_backfill(auto=True)
        else:
            state["backfill_scroll_at"] = now + 0.4
        return
    hwnd, area = state.get("hwnd"), state.get("area")
    if not hwnd or not area:
        state["backfill_scroll_at"] = now + 0.8
        return
    try:
        scroll_chat_up(hwnd, area, notches=8)
    except Exception:
        traceback.print_exc()
        state["backfill_auto"] = False
        ov.set_status("自动翻页失败，请手动向上滚，或检查微信窗口是否被遮挡", "warning")
        return
    done += 1
    state["backfill_page_done"] = done
    state["backfill_last_scroll_at"] = now
    state["backfill_scroll_at"] = now + 2.4
    ov.set_status(f"自动补录中：第 {done}/{pages} 页已向上翻，等待 OCR 识别…", "busy")


def tick():
    try:
        if instance and instance.requested():
            ov.wake()
        drain()
        _auto_scroll_tick()
        while not update_result.empty():
            latest, url = update_result.get()
            ov.set_update(latest, url)
        while not summary_result.empty():
            kind, title, info = summary_result.get()
            if kind == "rebuild":
                finish_rebuild(title, info)
            elif kind == "ok":
                if info:
                    ov.log(f"长期记忆摘要已更新（{title}，合并 {info} 块）")
            elif kind == "err":
                ov.log(f"长期记忆摘要更新失败（{title}）：{info}")
            elif kind == "more":
                maybe_summarize(title)
        while not review_result.empty():
            kind, title, info = review_result.get()
            if kind == "ok":
                changed = int(info.get("changed") or 0)
                deleted = int(info.get("deleted") or 0)
                if changed or deleted:
                    ov.log(f"存档 OCR 校对完成（{title}）：改正 {changed} 条，删除 {deleted} 条残片")
                    for ex in (info.get("examples") or [])[:4]:
                        if ex.get("new") is None:
                            ov.log(f"  删除：{ex.get('old')}")
                        else:
                            ov.log(f"  {ex.get('old')} → {ex.get('new')}")
                else:
                    ov.log(f"存档 OCR 校对完成（{title}）：未发现需要改的")
            elif kind == "err":
                ov.log(f"存档 OCR 校对失败（{title}）：{info}")
        process_replies()
    except Exception:
        traceback.print_exc()  # 一帧出错不退出
    ov.after(50, tick)


def _sanitize_proxy_env() -> None:
    """清掉 NO_PROXY 里的 IPv6 回环项：Windows 环境块可能同时带大写/小写两份，
    某些启动器（如 DSH）还会注入 ::1 / [::1]；内置 httpx2 把它们拼成 all://*[::1]，
    解析时直接报 Invalid port ':1]'，连正常的 OpenAI 兼容请求都建不起来。失败也不影响主流程。"""
    try:
        tokens = []
        for key in ("NO_PROXY", "no_proxy"):
            raw = os.environ.get(key, "")
            if raw:
                tokens.extend(t.strip() for t in raw.split(",") if t.strip())
        if tokens:
            kept = [t for t in tokens if t not in ("::1", "[::1]", "*[::1]")]
            value = ",".join(dict.fromkeys(kept))
            os.environ["NO_PROXY"] = value
            os.environ["no_proxy"] = value
    except Exception:
        pass


if __name__ == "__main__":  # Windows 的 spawn 会让子进程重新执行本文件，没这行就无限套娃开进程
    _sanitize_proxy_env()
    # 桌面启动器可能保留旧的环境变量，优先使用设置页写入的当前用户值。
    import winreg
    for key in (settings.LLM_ENV, settings.JEV_ENV):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as reg:
                saved = winreg.QueryValueEx(reg, key)[0]
                if saved:
                    os.environ[key] = saved
        except OSError:
            pass
    _sync_boundary()
    ctypes.windll.user32.SetProcessDPIAware()
    q = multiprocessing.Queue()
    capture_on = multiprocessing.Event()  # 父子进程共用的开关，置位=采集
    debug_on = multiprocessing.Event()  # 同上，置位=子进程往队列里送整帧给调试窗
    backfill_on = multiprocessing.Event()  # 置位=子进程改发整屏快照（历史补录模式）
    child = dbg = None
    ov = Overlay(on_fill=fill_reply, on_toggle_capture=on_toggle_capture,
                 on_profiles=open_profiles, on_samples=open_reply_samples,
                 on_toggle_debug=set_debug,
                 on_language_changed=on_language_changed, on_refresh=refresh_analysis,
                 on_clear_archive=clear_archive, on_delete_archive=delete_archive, on_rebuild=start_rebuild, on_backfill_toggle=set_backfill,
                 result_of=lambda t: chats.get(t, {}).get("result"))
    ov.bind_preferences(open_preferences)
    ov.first_paint()
    if "--startup-check" in sys.argv:
        # Offline smoke test: exercise the packaged UI without capture, updates or model calls.
        ov.open_settings()
        ov.first_paint()
        ov.after(250, ov.app.quit)
        ov.run()
        instance.close()
        raise SystemExit(0)
    threading.Thread(target=lambda: __import__("openai"), daemon=True).start()
    def resume_archives():
        if not settings.memory_enabled():
            return
        try:
            pending = iter(get_memory().list_chats())
        except Exception:
            return

        def next_chat():
            if runtime.pool.closed or not settings.memory_enabled():
                return
            item = next(pending, None)
            if item is None:
                return
            title = item["chat"]
            if chatapps.is_chat(title):
                try:
                    if chatapps.group_archive(get_memory().load(title)["messages"]):
                        ov.after(80, next_chat)
                        return
                    get_memory().repair(title)
                    if not maybe_proofread(title):
                        warm_semantics_bg(title)
                        maybe_summarize(title)
                except Exception:
                    traceback.print_exc()
            ov.after(80, next_chat)
        next_chat()

    ov.after(1500, resume_archives)
    try:
        state["hwnd"], found = find_chat_hwnd()
        state["app"] = found.key
    except RuntimeError:
        ov.set_capture(False, "未找到聊天窗口，打开后再开启采集")
    else:
        capture_on.set()
        child = spawn_worker()
    if settings.debug_view():  # 上次开着就直接开回来
        set_debug(True)
    if not settings.has_llm_key() and data_boundary.allows_cloud("drafting"):
        ov.set_status("请先在设置中配置模型", "warning")
        ov.after(0, ov.open_settings)
    if (settings.check_update() and update.parse_version(VERSION)
            and data_boundary.get_mode() != data_boundary.MODE_LOCAL_ONLY):  # 开发版没有版本号，不查也不烦源码用户
        threading.Thread(target=check_update_bg, daemon=True).start()
    ov.after(50, tick)
    try:
        ov.run()
    finally:
        instance.close()
        runtime.pool.invalidate(close=True)
        if child is not None:
            child.terminate()
