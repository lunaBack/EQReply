# -*- coding: utf-8 -*-
"""整条链的唯一入口：对话 → Jev 判断（Stage A，不看人设）→ 带着人设和判断起草 3 条（Stage B）
→ Jev 带着人设排序（Stage C）→ 结构化结果。

平台无关。SSE 消费者、悬浮窗、命令行 demo 都只调 analyze()。
"""
from __future__ import annotations

try:
    from .draft import draft_candidates
    from .jev_client import JevError, ask
    from .questions import JUDGE_QUESTIONS, build_rank_question, build_state, guidance_text
    from . import data_boundary
except ImportError:
    from draft import draft_candidates
    from jev_client import JevError, ask
    from questions import JUDGE_QUESTIONS, build_rank_question, build_state, guidance_text
    import data_boundary

if __package__:
    from .rubric import questions_for, classify, ordered
else:
    from rubric import questions_for, classify, ordered

_REPLY_IDX = {"reply_a": 0, "reply_b": 1, "reply_c": 2}


def _add_usage(total: dict, one: dict | None) -> None:
    """两次 Jev 调用的 usage 相加（tokens、cost）；非数字的字段后来的盖掉前面的。"""
    for k, v in (one or {}).items():
        total[k] = total.get(k, 0) + v if isinstance(v, (int, float)) else v


def analyze(messages: list, persona: str, context_note: str = "",
            model: str | None = None, timeout: float = 30, context: int = 20,
            provider: str = "deepseek", base_url: str | None = None,
            reply_to: str | None = None, thinking: bool = False,
            jev_provider: str = "openrouter", jev_model: str | None = None,
            memory: dict | None = None) -> dict:
    """messages: [(from, text)] from ∈ {her, me}，最新一条在最后；
    群聊里可以带第三项 name（说这句话的人），单聊不带。
    persona: 我的人设卡（自由文本，核心/persona.py 清洗；空 = 以真实样本为准）。
    context_note: 对象 / 场景备注，只作上下文、不决定语气（旧 relationship 降级后的字段）。
    context: 起草、判断、排序各看最近多少条消息（默认 20，用户设置里的「参考上下文」）。
    provider: 起草走哪家（core.providers.DRAFT_PROVIDERS），base_url 只有自定义来源要传。
    jev_provider / jev_model: 判断和排序走哪家、哪个模型（core.providers.JEV_PROVIDERS）。
    reply_to: 群聊里指定回复给谁；None = 正常回复。
    thinking: 起草时是否开思考模式，只影响起草，默认关。
    model / jev_model = None 用该来源的默认模型。

    返回 {candidates, best_index, best_reply, levels, answers, usage, reply_to}。
    levels 与原始候选顺序一致，缺失时显示待判断。
    只有对方最新说话时才有意义调它——是不是该触发由调用方判断（看 latest_from）。

    三段式（issue #4）：先让 Jev 答 7 道判断题（Stage A，state 不带 persona），把判断当小抄喂给起草；
    最后 Jev 只排序（Stage C，state 带 persona），同时按「合适」和「像本人」选。判断那次挂了就退回老路：
    盲起草 + 判断和排序一次问完，行为跟以前一样（合并的那次也用带 persona 的 state）。usage 是两次之和。
    """
    # 长期记忆（v0.3）：判断阶段只带摘要（别让一堆旧原话干扰「此刻」），排序阶段带摘要 + 相关片段。
    memory_a = {"summary": memory.get("summary")} if memory and memory.get("summary") else None
    # Stage A：判断该做什么——不给人设，免得「我平时爱开玩笑」把「是不是真生气」带偏
    state_a = build_state(messages, context_note=context_note, keep=context, reply_to=reply_to,
                          memory=memory_a)
    # Stage C：排序要同时看人设，state 里带上 chat.persona
    state_c = build_state(messages, context_note=context_note, keep=context,
                          reply_to=reply_to, persona=persona, memory=memory)
    usage: dict = {}
    answers: dict = {}
    judged = False
    intent_cloud = data_boundary.allows_cloud("intent")
    draft_cloud = data_boundary.allows_cloud("drafting")
    if not intent_cloud:
        # 纯本地：判断不出网，走本地启发式，绝不调用 ask()
        first = data_boundary.local_classify_intent(messages, context_note=context_note,
                                                    keep=context, reply_to=reply_to)
        answers = first.get("answers") or {}
        _add_usage(usage, first.get("usage"))
        judged = True
    else:
        try:
            first = ask(state_a, dict(JUDGE_QUESTIONS), timeout=timeout,
                        provider=jev_provider, model=jev_model)
            answers = first.get("answers") or {}
            _add_usage(usage, first.get("usage"))
            judged = True
        except data_boundary.LocalOnlyEgressError:
            raise  # 边界策略拦下的出网不退回任何云端调用
        except JevError:
            pass  # 退回盲起草 + 老的一次合问；错误不打日志（里面可能带请求内容）

    if draft_cloud:
        candidates = draft_candidates(messages, persona, context_note=context_note,
                                      provider=provider, model=model,
                                      base_url=base_url, timeout=timeout, keep=context,
                                      reply_to=reply_to, thinking=thinking,
                                      guidance=guidance_text(answers) if judged else None,
                                      memory=memory)
    else:
        # 纯本地：起草不出网，用本地模板护栏
        local_res = data_boundary.local_draft_replies(messages, persona,
                                                      target=reply_to, keep=context)
        candidates = local_res.get("candidates") or []
    if not candidates:  # 注入过滤可以把起草结果全扔掉；接着取 [0] 会 IndexError
        raise JevError("起草结果没有可用候选回复")

    questions = {} if judged else dict(JUDGE_QUESTIONS)
    if len(candidates) >= 2:  # 起草只给了 1 条就没什么可排的，判断题照问
        questions.update(build_rank_question(candidates))
    if judged or questions:
        second = {}
        if intent_cloud:  # 纯本地：排序不出网，保留 Stage A 的本地判断，按第一条推荐
            try:
                enhanced = {"chat": {**state_c["chat"], "options": candidates}}
                try:
                    second = ask(enhanced, {**questions, **questions_for(len(candidates))},
                                 timeout=timeout, provider=jev_provider, model=jev_model)
                except data_boundary.LocalOnlyEgressError:
                    raise
                except JevError as exc:
                    if not questions or exc.status not in (400, 413, 422):
                        raise
                    second = ask(state_c, questions, timeout=timeout,
                                 provider=jev_provider, model=jev_model)
            except JevError:
                if not judged:  # 老路只有这一次调用，挂了就是挂了
                    raise
                second = {}  # 判断还在，只是没排上序：下面按第一条推荐
        answers = {**answers, **(second.get("answers") or {})}
        _add_usage(usage, second.get("usage"))

    if len(candidates) == 1:
        answers.pop("best_reply", None)
    best_key = (answers.get("best_reply") or {}).get("choice")
    best_index = _REPLY_IDX.get(best_key, 0)  # 解析不出就退第一条
    if best_index >= len(candidates):
        best_index = 0

    levels = classify(len(candidates), answers)
    best_index = ordered(levels, best_index)[0]
    return {
        "candidates": candidates,
        "best_index": best_index,
        "best_reply": candidates[best_index],
        "levels": levels,
        "answers": answers,
        "usage": usage,
        "reply_to": reply_to,
    }


if __name__ == "__main__":
    # ponytail: 全程 mock（不联网），只验状态流转和返回形状。会坏的地方：
    # Stage A 误带 persona、Stage C 没带 persona、Jev 挂了没退回老路、候选被过滤光时 IndexError。
    import sys
    from unittest.mock import patch

    main_mod = sys.modules[__name__]
    persona = "## 我是谁\n话少，爱损人，冷幽默\n## 我绝不会说的话\n客服腔"
    note = "大学室友，平时互损"
    msgs = [
        ("her", "在吗"), ("me", "咋"), ("her", "周末去爬山吗"), ("me", "行 几点"),
        ("her", "八点地铁口"), ("me", "可以 我带水"), ("her", "那就这么定了"),
    ]
    cands = ["行，八点见", "好呀！期待周末一起爬山呢", "八点地铁口，我带水"]
    rank_ans = {"best_reply": {"type": "choice", "choice": "reply_c", "confidence": 0.8,
                               "probabilities": {"reply_a": 0.2, "reply_b": 0.1, "reply_c": 0.7}}}
    judge_ans = {"best_action": {"type": "choice", "choice": "make_plan"},
                 "she_needs": {"type": "choice", "choice": "action"}}
    usage_one = {"input_tokens": 10, "output_tokens": 5}

    # 1) 正常情况下：两次 Jev 调用；Stage A 状态无 persona，Stage C 状态带 persona；
    #    起草拿到 persona + context_note；返回形状不变。
    seen = {"asks": [], "drafts": []}

    def fake_ask(state, questions, timeout=20, provider="openrouter", model=None):
        seen["asks"].append({"state": state, "questions": questions,
                             "timeout": timeout, "provider": provider, "model": model})
        if len(seen["asks"]) == 1:
            return {"answers": judge_ans, "usage": usage_one}
        return {"answers": rank_ans, "usage": usage_one}

    def fake_draft(messages, persona_arg, context_note="", **kw):
        seen["drafts"].append({"messages": messages, "persona": persona_arg,
                               "context_note": context_note, "kw": kw})
        return list(cands)

    with patch.object(main_mod, "ask", fake_ask), \
         patch.object(main_mod, "draft_candidates", fake_draft):
        out = analyze(msgs, persona, context_note=note, model="m", provider="deepseek",
                      base_url="http://x", reply_to="阿杰", thinking=True,
                      jev_provider="typesafe", jev_model="jev-x", context=5)
    assert set(out) == {"candidates", "best_index", "best_reply", "levels", "answers",
                        "usage", "reply_to"}, set(out)
    assert out["candidates"] == cands and out["best_index"] == 2
    assert out["best_reply"] == "八点地铁口，我带水"
    assert out["levels"] == ["unrated"] * 3 and out["reply_to"] == "阿杰"
    assert out["answers"]["best_action"]["choice"] == "make_plan"
    assert out["answers"]["best_reply"]["choice"] == "reply_c"
    assert out["usage"] == {"input_tokens": 20, "output_tokens": 10}
    assert len(seen["asks"]) == 2
    first, second = seen["asks"]
    assert "persona" not in first["state"]["chat"], first["state"]["chat"].keys()
    assert first["state"]["chat"]["context_note"] == note
    assert second["state"]["chat"]["persona"] == persona
    assert second["state"]["chat"]["context_note"] == note
    assert set(first["questions"]) == set(JUDGE_QUESTIONS)
    assert set(second["questions"]) == {"best_reply"} | set(questions_for(3))
    rank_text = second["questions"]["best_reply"]["instructions"]
    assert "appropriate" in rank_text and "state.chat.persona" in rank_text
    assert "sounds like me" in rank_text and "customer-service" in rank_text
    assert second["state"]["chat"]["messages"][-1]["text"] == "那就这么定了"
    assert len(first["state"]["chat"]["messages"]) == 5  # keep = context
    assert first["timeout"] == 30 and first["provider"] == "typesafe" and first["model"] == "jev-x"
    assert len(seen["drafts"]) == 1
    d = seen["drafts"][0]
    assert d["persona"] == persona and d["context_note"] == note
    assert d["messages"] is msgs
    assert d["kw"]["provider"] == "deepseek" and d["kw"]["model"] == "m"
    assert d["kw"]["base_url"] == "http://x" and d["kw"]["keep"] == 5
    assert d["kw"]["reply_to"] == "阿杰" and d["kw"]["thinking"] is True
    assert "商量具体安排" in d["kw"]["guidance"]  # guidance_text 里 best_action/she_needs 的中文
    assert "relationship" not in out and "style" not in out  # 没把旧字段带回返回结构

    # 2) Stage A 挂了 → 退回老路：一次合问（7 道判断 + 排序），state 仍带 persona；不抛错。
    seen["asks"].clear()
    seen["drafts"].clear()
    seq = [JevError("boom"), {"answers": rank_ans, "usage": usage_one}]

    def fake_ask_fallback(state, questions, **kw):
        seen["asks"].append({"state": state, "questions": questions})
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    with patch.object(main_mod, "ask", fake_ask_fallback), \
         patch.object(main_mod, "draft_candidates", fake_draft):
        out = analyze(msgs, persona, context_note=note, context=20)
    assert out["best_index"] == 2 and out["candidates"] == cands
    assert len(seen["asks"]) == 2  # Stage A 失败一次 + 老路合并问一次
    combined = seen["asks"][1]
    assert "best_reply" in combined["questions"] and "best_action" in combined["questions"]
    assert combined["state"]["chat"]["persona"] == persona
    assert "persona" not in seen["asks"][0]["state"]["chat"]
    assert seen["drafts"][0]["kw"]["guidance"] is None  # 判断没拿到 → 盲起草
    assert seen["drafts"][0]["kw"]["keep"] == 20

    # 3) 老路里唯一一次 Jev 调用也挂了 → JevError 上抛（行为跟以前一样）。
    with patch.object(main_mod, "ask", lambda *a, **kw: (_ for _ in ()).throw(JevError("down"))), \
         patch.object(main_mod, "draft_candidates", fake_draft):
        try:
            analyze(msgs, persona)
            raise SystemExit("应当抛错")
        except JevError as e:
            assert "down" in str(e)

    # 4) Stage A 成功但 Stage C 挂了 → 不抛错，按第一条推荐，分数清零。
    seen["asks"].clear()
    seq2 = [{"answers": judge_ans, "usage": usage_one}, JevError("rank down")]

    def fake_ask_rankfail(state, questions, **kw):
        seen["asks"].append({"state": state, "questions": questions})
        item = seq2.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    with patch.object(main_mod, "ask", fake_ask_rankfail), \
         patch.object(main_mod, "draft_candidates", fake_draft):
        out = analyze(msgs, persona, context_note=note)
    assert out["best_index"] == 0 and out["best_reply"] == cands[0]
    assert out["levels"] == ["unrated"] * len(out["candidates"])
    assert out["usage"] == usage_one and out["answers"] == judge_ans

    # 5) 只有 1 条候选：仍独立分类，不比较胜率；best_index 固定 0。
    seen["asks"].clear()
    with patch.object(main_mod, "ask", fake_ask), \
         patch.object(main_mod, "draft_candidates", lambda *a, **kw: ["只有一条"]):
        out = analyze(msgs, persona)
    assert len(seen["asks"]) == 2 and out["best_index"] == 0
    assert out["best_reply"] == "只有一条" and out["levels"] == ["unrated"] * len(out["candidates"])

    # 6) 候选被过滤光时要抛 JevError，不能在取第一条时 IndexError。
    with patch.object(main_mod, "ask", return_value={"answers": {}, "usage": {}}), \
         patch.object(main_mod, "draft_candidates", return_value=[]):
        try:
            analyze([("her", "hello")], persona)
            raise SystemExit("应当抛错")
        except JevError as e:
            assert "没有可用候选" in str(e)

    # 7) 空 persona 也要在 Stage C 的 state 里带 chat.persona=""（Jev 排序指令按它兜底）。
    seen["asks"].clear()
    with patch.object(main_mod, "ask", fake_ask), \
         patch.object(main_mod, "draft_candidates", fake_draft):
        analyze(msgs, "")
    assert "persona" not in seen["asks"][0]["state"]["chat"]  # Stage A 仍然不带
    assert seen["asks"][1]["state"]["chat"]["persona"] == ""  # Stage C 显式带空串
    print("engine ok")
