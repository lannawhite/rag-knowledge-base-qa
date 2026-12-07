# -*- coding: utf-8 -*-
"""嵌入与索引持久化：知识库状态（chunks / FAISS / BM25）与建库、存取逻辑。

注意：chunks / index / bm25 是可被重建的模块级状态，其他模块请通过
`kb_index.chunks` 这样的属性访问，不要 `from kb_index import chunks`，
否则会拿到旧引用。
"""
import json
import os

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import BASE_DIR
from documents import chunk_text, read_file, tokenize

# 嵌入模型：优先用仓库内本地权重（离线可用），没有则按模型名自动下载
_LOCAL_MODEL_DIR = os.path.join(BASE_DIR, "bge-small-zh-v1.5")
MODEL_SOURCE = _LOCAL_MODEL_DIR if os.path.isdir(_LOCAL_MODEL_DIR) else "BAAI/bge-small-zh-v1.5"
print(f"正在加载嵌入模型 {MODEL_SOURCE} ...（首次运行需要下载）")
embedder = SentenceTransformer(MODEL_SOURCE)

# 知识库持久化目录
STORE_DIR = os.path.join(BASE_DIR, "kb_store")
INDEX_PATH = os.path.join(STORE_DIR, "index.faiss")
CHUNKS_PATH = os.path.join(STORE_DIR, "chunks.json")

# 全局知识库状态
chunks = []          # 所有文本块，每项为 {"text", "source", "page"}
index = None         # FAISS 向量索引
bm25 = None          # BM25 稀疏检索器
oov_idf = 1.0        # 语料中最稀有词的 IDF，作为未登录词的替代值


def _rebuild_bm25() -> None:
    """根据当前 chunks 重建 BM25 索引（BM25 体积小，从文本重建代价可忽略）"""
    global bm25, oov_idf
    if chunks:
        bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        oov_idf = max(bm25.idf.values())  # 未登录词按最稀有词计
    else:
        bm25, oov_idf = None, 1.0


def save_store() -> None:
    """持久化：FAISS 索引 + 文本块，重启后无需重新索引"""
    os.makedirs(STORE_DIR, exist_ok=True)
    if index is not None:
        faiss.write_index(index, INDEX_PATH)
        with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False)


def load_store() -> str:
    """启动时加载已持久化的知识库（若有）"""
    global index, chunks
    if not (os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH)):
        return ""
    try:
        index = faiss.read_index(INDEX_PATH)
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # 兼容旧版只存字符串的 kb_store：补上来源字段，避免读旧库直接崩
        chunks = [c if isinstance(c, dict) else {"text": c, "source": "历史数据", "page": None}
                  for c in raw]
        _rebuild_bm25()
        return f"已从本地加载知识库：{len(chunks)} 个文本块（无需重新索引）"
    except Exception:
        return ""


def clear_store() -> str:
    """清空知识库（内存 + 磁盘）"""
    global index, chunks, bm25
    index, chunks, bm25 = None, [], None
    for p in (INDEX_PATH, CHUNKS_PATH):
        if os.path.exists(p):
            os.remove(p)
    return "知识库已清空"


def build_index(files):
    """上传文件后重建知识库：切分 → 向量化 → FAISS + BM25 → 持久化"""
    global chunks, index
    if not files:
        return "请先上传至少一个文档（支持 txt / md / pdf）"
    chunks = []
    for f in files:
        name = os.path.basename(f.name)
        try:
            for text, page in read_file(f.name):
                for piece in chunk_text(text):
                    chunks.append({"text": piece, "source": name, "page": page})
        except Exception as e:
            return f"读取 {name} 失败：{e}"

    if not chunks:
        return "文档内容为空或过短（有效文本不足 30 字），无法构建知识库"

    # 向量化并归一化（归一化后内积 = 余弦相似度）
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)          # 内积索引（精确检索，小库够用）
    index.add(np.array(vectors, dtype="float32"))
    _rebuild_bm25()
    save_store()
    total_chars = sum(len(c["text"]) for c in chunks)
    hint = "（内容较少，请确认上传的是目标文档）" if total_chars < 300 else ""
    return (f"知识库构建完成：共 {len(chunks)} 个文本块（来自 {len(files)} 个文件），"
            f"已持久化到 kb_store/{hint}")
