# -*- coding: utf-8 -*-
"""全局配置：路径、密钥、切块 / 检索 / Agent 参数。"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_api_key() -> str:
    """优先读环境变量 ZHIPU_API_KEY；没有则读本地 api_key.txt（该文件已被 .gitignore 忽略，不会上传）"""
    key = os.environ.get("ZHIPU_API_KEY", "")
    if not key:
        key_file = os.path.join(BASE_DIR, "api_key.txt")
        if os.path.exists(key_file):
            with open(key_file, "r", encoding="utf-8") as f:
                key = f.read().strip()
    return key


API_KEY = _load_api_key()
LLM_MODEL = "glm-4-flash"       # 智谱免费模型

# 文本切块
CHUNK_SIZE = 300                # 每个文本块最大字符数
CHUNK_OVERLAP = 50              # 相邻块重叠字符数（保证语义不断裂）

# 混合检索与门控
TOP_K = 3                       # 融合排序后最终交给 LLM 的片段数
CANDIDATE_K = 8                 # 每路检索（向量 / BM25）先各召回的候选数
SIM_THRESHOLD = 0.45            # 语义门控：余弦相似度绝对阈值（实测相关 0.56~0.60 / 无关 0.17~0.42）
BM25_GATE_RATIO = 0.45          # 词面门控：BM25 分 / 该查询的 IDF 上界（绝对比例，与候选集无关）
BM25_WEIGHT = 0.3               # 融合分 = (1-BM25_WEIGHT)*余弦 + BM25_WEIGHT*词面匹配度
VECTOR_WEIGHT = 1.0 - BM25_WEIGHT

# Agent
MAX_TOOL_ROUNDS = 3             # Agent 单次回答中最多允许的工具调用轮数
