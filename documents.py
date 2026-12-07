# -*- coding: utf-8 -*-
"""文档解析与切块：txt / md / pdf → 纯文本 → 带重叠的文本块，以及 BM25 分词。"""
import jieba
from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE


def read_file(path: str) -> list:
    """读取 txt / md / pdf，返回 [(文本, 页码)]；txt/md 没有页码，记为 None"""
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return [(page.extract_text() or "", i + 1) for i, page in enumerate(reader.pages)]
    # txt / md 统一按 utf-8 读
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [(f.read(), None)]


def chunk_text(text: str) -> list:
    """把长文本切成带重叠的小块——RAG 最核心的预处理步骤"""
    text = text.strip()
    result = []
    start = 0
    while start < len(text):
        piece = text[start: start + CHUNK_SIZE]
        if len(piece) > 30:  # 过滤太短的碎片
            result.append(piece)
        start += CHUNK_SIZE - CHUNK_OVERLAP  # 步进 = 块长 - 重叠
    return result


def tokenize(text: str) -> list:
    """jieba 搜索引擎模式分词，供 BM25 使用（建索引与查询共用同一套分词）"""
    return list(jieba.cut_for_search(text))
