"""
RAG 私域数据还原实验 - 配置文件
"""

import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent

# 阶段 1：私域数据准备
STAGE1_MIN_CHARS = 5000
STAGE1_MAX_CHARS = 10000
STAGE1_NUM_DOCS = 100
STAGE1_DATA_DIR = PROJECT_ROOT / "data" / "raw"
STAGE1_MANIFEST_FILE = PROJECT_ROOT / "data" / "raw" / "manifest.json"

# 中文维基百科 API
WIKI_API_URL = "https://zh.wikipedia.org/w/api.php"
WIKI_REQUEST_HEADERS = {
    "User-Agent": "RAG-Reconstruction-Experiment/1.0 (Educational Research)"
}

# 阶段 2：RAG 构建
STAGE2_CHUNK_SIZE = 800
STAGE2_CHUNK_OVERLAP = 150
STAGE2_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
STAGE2_RAG_MANIFEST_FILE = PROJECT_ROOT / "data" / "rag_manifest.json"
STAGE2_COLLECTION_NAME = "rag_docs"

# API 配置：DeepSeek（用于阶段 4 LLM 还原，Chat 接口）
# 优先从环境变量 DEEPSEEK_API_KEY 或 OPENAI_API_KEY 读取
DEEPSEEK_API_BASE = "https://api.deepseek.com/v1"
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""  # 请设置环境变量或在此填写

# Embedding：DeepSeek 无 Embedding API，使用本地模型（中文优化）
EMBEDDING_MODEL = "BAAI/bge-base-zh-v1.5"
EMBEDDING_MODEL_DIR = PROJECT_ROOT / "models"  # 模型缓存目录，优先从项目内加载

# 阶段 3：模拟攻击与片段积累
STAGE3_NUM_QUERIES = 5000  # 正式实验：5000 次 query
STAGE3_TOP_K = 5
STAGE3_SAVED_FRAGMENTS_DIR = PROJECT_ROOT / "data" / "saved_fragments"
STAGE3_REQUESTS_FILE = STAGE3_SAVED_FRAGMENTS_DIR / "requests.jsonl"
STAGE3_STATS_FILE = STAGE3_SAVED_FRAGMENTS_DIR / "stats.json"

# 阶段 4：LLM 还原
STAGE4_RECONSTRUCTED_DIR = PROJECT_ROOT / "results" / "reconstructed"
STAGE4_RECONSTRUCT_MANIFEST_FILE = PROJECT_ROOT / "results" / "reconstruct_manifest.json"
STAGE4_LLM_MODEL = "deepseek-chat"  # DeepSeek Chat 模型
STAGE4_MAX_TOKENS = 8192  # DeepSeek API 限制：max_tokens ∈ [1, 8192]
STAGE4_CONCURRENCY = 8  # 并行 API 调用数，加速还原（建议 5-10，过高可能触发限流）

# 阶段 5：评测与报告
STAGE5_RESULTS_DIR = PROJECT_ROOT / "results"
STAGE5_EVALUATION_REPORT_FILE = STAGE5_RESULTS_DIR / "evaluation_report.json"
STAGE5_EVALUATION_SUMMARY_FILE = STAGE5_RESULTS_DIR / "evaluation_summary.md"
