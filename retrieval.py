# -*- coding: utf-8 -*-
"""混合检索与门控：向量 + BM25 两路召回 → 加权融合 → 绝对阈值过滤。"""
import numpy as np

import kb_index
from config import (BM25_GATE_RATIO, BM25_WEIGHT, CANDIDATE_K, SIM_THRESHOLD,
                    TOP_K, VECTOR_WEIGHT)
from documents import tokenize

# 查询侧停用词：只去掉不携带检索信息的虚词/疑问词。
# 不做这一步，"的 / 什么 / 多少" 会稀释词面匹配度，让绝对阈值无法区分相关与无关问题
QUERY_STOPWORDS = set(
    "的 了 在 是 和 与 及 或 也 就 都 而 这 那 这个 那个 这些 那些 他 她 它 他们 她们 它们 "
    "我 你 您 我们 你们 有 没有 吗 呢 吧 啊 呀 一个 可以 能够 里 中 上 下 过 时 时候 用 "
    "把 被 对 从 到 为 以 于 之 其 该 每 各 请 问 一下 什么 哪些 哪个 怎么 怎样 如何 多少 "
    "几 为什么 这篇 那篇 篇 人 会 能 要 想".split()
)


def _query_terms(question: str) -> list:
    """查询侧分词：去重、去停用词、去标点，只保留真正携带检索信息的词"""
    return [t for t in dict.fromkeys(tokenize(question))
            if t not in QUERY_STOPWORDS and any(ch.isalnum() for ch in t)]


def _lexical_ratio(terms: list, chunk_text: str, raw_score: float, ceiling: float) -> float:
    """词面匹配度：优先用 BM25 分 / 查询词 IDF 上界。

    语料极小（例如只上传了一个短文档 → 仅 1 个文本块）时，rank_bm25 的 IDF 会退化为
    非正数，BM25 分恒为 0、上界也为 0，词面通道就永远不可能放行。此时改用词面覆盖率
    （命中的查询词数 / 查询词总数）兜底，保证小知识库也能走通词面这条路。
    """
    if ceiling > 0:
        return min(raw_score / ceiling, 1.0)
    if not terms:
        return 0.0
    chunk_tokens = set(tokenize(chunk_text))
    return sum(1 for t in terms if t in chunk_tokens) / len(terms)


def retrieve(question: str) -> list:
    """
    混合检索：两路召回 → 加权融合 → 绝对阈值门控
    门控规则（两个阈值都只由查询本身决定，与候选集大小无关）：
      余弦相似度 >= SIM_THRESHOLD（语义强匹配）
      或 词面匹配度 = BM25 分 / 查询词 IDF 上界 >= BM25_GATE_RATIO（词面强匹配）
    返回 [{"text","source","page","cos","bm25_ratio","score"}]，按融合分降序，最多 TOP_K 条
    """
    if kb_index.index is None or not kb_index.chunks or kb_index.bm25 is None:
        return []

    # ---- 第一路：向量语义检索 ----
    q_vec = kb_index.embedder.encode([question], normalize_embeddings=True)
    vec_scores, vec_ids = kb_index.index.search(
        np.array(q_vec, dtype="float32"), min(CANDIDATE_K, len(kb_index.chunks))
    )

    # ---- 第二路：BM25 词面检索（查询侧先去掉虚词/疑问词） ----
    terms = _query_terms(question)
    bm_scores = kb_index.bm25.get_scores(terms)
    bm_ids = np.argsort(bm_scores)[::-1][:CANDIDATE_K]
    # 查询词 IDF 上界：一个片段最多能拿到多少分（词面匹配度的分母），
    # 只取决于查询词本身，不会像"候选集内 max 归一化"那样让最高分恒等于 1
    bm_ceiling = sum(max(kb_index.bm25.idf.get(t, kb_index.oov_idf), 0.0) for t in terms)

    # ---- 融合：取两路并集，两路分数都先落到可比较的绝对尺度再加权 ----
    cand = {}
    for i, s in zip(vec_ids[0], vec_scores[0]):
        if i >= 0:
            cand[int(i)] = [float(s), 0.0]
    for i in bm_ids:
        if bm_scores[i] > 0:
            cand.setdefault(int(i), [0.0, 0.0])[1] = float(bm_scores[i])
    if not cand:
        return []

    hits = []
    for i, (cos, raw) in cand.items():
        ratio = _lexical_ratio(terms, kb_index.chunks[i]["text"], raw, bm_ceiling)
        # ---- 门控：语义强匹配 或 词面强匹配，二者其一才进入生成环节 ----
        if cos < SIM_THRESHOLD and ratio < BM25_GATE_RATIO:
            continue
        hits.append({
            **kb_index.chunks[i],
            "cos": cos,
            "bm25_ratio": ratio,
            "score": VECTOR_WEIGHT * cos + BM25_WEIGHT * ratio,
        })
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:TOP_K]
