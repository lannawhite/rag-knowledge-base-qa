# -*- coding: utf-8 -*-
"""界面层：Gradio 多轮对话界面与聊天回调。"""
import traceback
from html import escape

import gradio as gr

import config
import kb_index
from agent import agent_reply, pure_retrieve_reply


def chat_respond(message: str, history: list):
    """Gradio 回调：维护多轮对话历史，调用 Agent（或降级纯检索）"""
    message = (message or "").strip()
    if not message:
        return "", history, ""
    if kb_index.index is None or not kb_index.chunks:
        history = history + [{"role": "user", "content": message},
                             {"role": "assistant", "content": "知识库为空，请先上传文档并点击「构建知识库」。"}]
        return "", history, '<div style="color:#888">（知识库为空，暂无检索依据）</div>'
    try:
        if config.API_KEY:
            reply, sources = agent_reply(history, message)
        else:
            reply, sources = pure_retrieve_reply(message)
        history = history + [{"role": "user", "content": message},
                             {"role": "assistant", "content": reply}]
        return "", history, sources
    except Exception as e:
        # 出错时把真实原因显示在界面上，方便定位（比如 Key 无效 / SDK 版本 / 网络）
        history = history + [{"role": "user", "content": message},
                             {"role": "assistant", "content": f"出错了：{type(e).__name__}: {e}"}]
        return "", history, f'<pre style="white-space:pre-wrap">{escape(traceback.format_exc())}</pre>'


def build_demo() -> gr.Blocks:
    """构建 Gradio 界面（构建知识库 / 清空 / 多轮问答 / 检索依据）"""
    with gr.Blocks(title="RAG 知识库问答 Agent") as demo:
        gr.Markdown(
            "# RAG 本地知识库问答 Agent\n"
            "上传文档 → 自动切分与向量化 → **混合检索(向量+BM25)** + **绝对阈值门控** → "
            "**Function Calling 自主检索** → 多轮对话问答"
        )
        with gr.Row():
            files = gr.File(label="上传知识库文档（txt / md / pdf，可多选）", file_count="multiple")
            with gr.Column():
                build_btn = gr.Button("构建知识库", variant="primary")
                clear_btn = gr.Button("清空知识库", variant="stop")
        build_status = gr.Textbox(label="知识库状态", interactive=False)
        build_btn.click(kb_index.build_index, inputs=files, outputs=build_status)
        clear_btn.click(kb_index.clear_store, inputs=None, outputs=build_status)

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="对话", height=420)
                question = gr.Textbox(label="你的问题（支持多轮追问）",
                                      placeholder="例如：这个人掌握哪些深度学习框架？")
            with gr.Column(scale=2):
                gr.Markdown("### 检索到的原文依据\n点击片段标题可展开全文核对")
                sources_box = gr.HTML()
        question.submit(chat_respond, [question, chatbot], [question, chatbot, sources_box])
    return demo
