# -*- coding: utf-8 -*-
"""
RAG 本地知识库问答 Agent —— 启动入口
================================================
完整链路：
  上传文档 → 文本切分 → 向量化(Embedding) → FAISS + BM25 混合检索
  → LLM Function Calling 自主决策是否检索 → 基于检索结果生成回答
  → Gradio 多轮对话界面（附原文依据，防幻觉）

模块划分：
  config.py     全局配置（路径、密钥、切块/检索/Agent 参数）
  documents.py  文档解析与切块（txt / md / pdf → 文本块）+ BM25 分词
  kb_index.py   嵌入与索引持久化（chunks / FAISS / BM25 状态与建库、存取）
  retrieval.py  混合检索与门控（向量 + BM25 融合、绝对阈值过滤）
  agent.py      LLM 调用与工具循环（Function Calling 自主检索）
  ui.py         Gradio 界面层与聊天回调

运行方式：
  1. 设置智谱 API Key（见 README.md，不设置也能用，退化为纯检索模式）
  2. python app.py
  3. 浏览器打开 http://127.0.0.1:7860
"""
from kb_index import load_store
from ui import build_demo

if __name__ == "__main__":
    _boot_msg = load_store()
    if _boot_msg:
        print(_boot_msg)
    build_demo().launch()  # 自动打开 http://127.0.0.1:7860
