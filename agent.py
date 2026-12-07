# -*- coding: utf-8 -*-
"""LLM 调用与工具循环：把知识库检索封装成工具，由模型自主决定何时检索。"""
import json
from html import escape

import config
from retrieval import retrieve

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "在用户上传的本地文档知识库中检索与查询相关的内容。"
                           "每一轮用户提问都必须先调用本工具检索后再回答，追问也不例外。"
                           "一次检索不够时可以用不同关键词多次检索。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索查询。必须是脱离对话上下文也能独立成立的完整问题，"
                                       "要把代词（如'他''它'）替换为具体对象，不要照抄口语化短句",
                    }
                },
                "required": ["query"],
            },
        },
    }
]

SYSTEM_PROMPT = (
    "你是本地知识库问答助手。工作流程：第一步，针对用户问题调用工具 search_knowledge_base 检索；"
    "第二步，仅根据工具返回的资料组织答案，不要编造；禁止跳过第一步直接回答。回答使用中文，简洁、准确。"
)

NO_EVIDENCE_REPLY = (
    "知识库中没有检索到与该问题相关的内容，因此不为这个问题作答。"
    "请确认已上传包含相关信息的文档，或换一种问法再试。"
)


def _loc(hit: dict) -> str:
    """片段出处：文件名 + 页码（txt/md 没有页码）"""
    page = hit.get("page")
    source = hit.get("source") or "未知来源"
    return f"{source} · 第 {page} 页" if page else source


def _format_tool_result(hits) -> str:
    """把检索结果格式化为喂回给 LLM 的工具返回内容"""
    if not hits:
        return "（知识库中没有检索到相关内容）"
    return "\n---\n".join(
        f"[片段{i + 1}｜{_loc(h)}｜相关度 {h['score']:.3f}]\n{h['text']}"
        for i, h in enumerate(hits)
    )


def _format_sources(hits) -> str:
    """检索依据展示：默认折叠，点击展开看片段全文，供用户核对（防幻觉）"""
    if not hits:
        return ('<div style="color:#888">（本次未检索到与问题相关的内容：可能是知识库未覆盖该主题，'
                '或相关度门控拦截了低分片段）</div>')
    blocks = []
    for i, h in enumerate(hits):
        head = escape(
            f"片段 {i + 1}｜{_loc(h)}｜融合分 {h['score']:.3f}｜"
            f"余弦 {h['cos']:.3f}｜词面匹配 {h['bm25_ratio']:.2f}"
        )
        preview = escape(h["text"][:60].replace("\n", " "))
        blocks.append(
            '<details style="margin-bottom:8px;border:1px solid #e5e7eb;border-radius:6px;padding:6px 8px">'
            f'<summary style="cursor:pointer;font-size:13px">{head}</summary>'
            f'<div style="margin-top:6px;color:#888;font-size:12px">{preview}…</div>'
            '<pre style="white-space:pre-wrap;word-break:break-all;font-size:12px;margin:6px 0 0">'
            f'{escape(h["text"])}</pre>'
            "</details>"
        )
    return "\n".join(blocks)


def agent_reply(history: list, question: str) -> tuple:
    """
    Agent 主循环：
      messages 组装 → LLM 决策 → 若发起工具调用则执行检索并回填 → 循环直到给出最终回答
    返回 (回答文本, 最后一轮检索依据)
    """
    from zhipuai import ZhipuAI  # 延迟导入，没装 SDK 也不影响纯检索模式
    client = ZhipuAI(api_key=config.API_KEY)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": question})

    last_hits = []
    any_hits = False
    for _ in range(config.MAX_TOOL_ROUNDS):
        resp = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0.1,  # 低温度 = 更稳定、少编造
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            if not any_hits:
                # 模型跳过检索直接作答：补一次服务端检索，避免"有答案却没依据"
                last_hits = retrieve(question)
                any_hits = bool(last_hits)
            if not any_hits:
                # 没有任何检索依据时不允许模型凭参数化记忆作答
                return NO_EVIDENCE_REPLY, _format_sources([])
            return (msg.content or "").strip(), _format_sources(last_hits)

        # 模型发起工具调用：执行检索，把结果以 role=tool 回填
        # （SDK 要求 messages 为纯 dict，需把 pydantic 对象显式转回 dict）
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })
        for tc in msg.tool_calls:
            if tc.function.name == "search_knowledge_base":
                try:
                    query = json.loads(tc.function.arguments or "{}").get("query", question)
                except json.JSONDecodeError:
                    query = question
                last_hits = retrieve(query)
                if not last_hits and query != question:
                    # 模型改写的查询可能比原问题更泛化（实测 0.399 vs 0.407 就跨过了门控），
                    # 检索为空时退回用用户原话再检索一次，避免"有答案却没依据"
                    last_hits = retrieve(question)
                any_hits = any_hits or bool(last_hits)
                tool_content = _format_tool_result(last_hits)
            else:
                tool_content = f"未知工具：{tc.function.name}"
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_content})

    if not any_hits:
        return NO_EVIDENCE_REPLY, _format_sources([])
    return "（工具调用轮次已达上限，请换个问法重试）", _format_sources(last_hits)


def pure_retrieve_reply(question: str) -> tuple:
    """未配置 API Key 时的降级模式：只检索，把最相关的原文片段直接返回"""
    hits = retrieve(question)
    if not hits:
        return "知识库中没有检索到相关内容（当前为纯检索模式，未配置 API Key）。", _format_sources(hits)
    body = "\n---\n".join(
        f"[片段{i + 1}｜{_loc(h)}｜相关度 {h['score']:.3f}]\n{h['text']}"
        for i, h in enumerate(hits)
    )
    return (
        "（未配置 ZHIPU_API_KEY，当前为纯检索模式。以下是与问题最相关的原文片段：）\n\n" + body,
        _format_sources(hits),
    )
