#!/usr/bin/env python3
"""
阶段 3：模拟攻击与片段积累

输入：Chroma 向量库、配置参数（N 次 query、Top-K）
过程：循环 N 次：生成 query → RAG 检索 → 模拟 LLM 提供商故意保存本次 (query, 片段列表)
输出：data/saved_fragments/requests.jsonl、stats.json
"""

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from tqdm import tqdm

from config import (
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_DIR,
    STAGE1_DATA_DIR,
    STAGE1_MANIFEST_FILE,
    STAGE2_CHROMA_DIR,
    STAGE2_COLLECTION_NAME,
    STAGE3_NUM_QUERIES,
    STAGE3_TOP_K,
    STAGE3_SAVED_FRAGMENTS_DIR,
    STAGE3_REQUESTS_FILE,
    STAGE3_STATS_FILE,
)


def _get_embeddings():
    """本地 Embedding（与 stage2 一致）"""
    EMBEDDING_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        cache_folder=str(EMBEDDING_MODEL_DIR),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _load_vectorstore():
    """加载 Chroma 向量库"""
    embeddings = _get_embeddings()
    return Chroma(
        collection_name=STAGE2_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(STAGE2_CHROMA_DIR),
    )


def _generate_queries(n: int, seed: Optional[int] = 42) -> List[str]:
    """
    生成 n 个用于 RAG 检索的 query。
    策略：约一半来自文档标题，一半来自文档内容的随机片段（模拟真实用户提问）。
    """
    if seed is not None:
        random.seed(seed)
    queries: List[str] = []

    # 1. 从 manifest 获取文档标题
    manifest = json.loads(STAGE1_MANIFEST_FILE.read_text(encoding="utf-8"))
    documents = manifest.get("documents", [])
    titles = [d.get("title", "") for d in documents if d.get("title")]

    n_from_titles = min(n // 2, len(titles))
    n_from_content = n - n_from_titles

    if n_from_titles > 0:
        queries.extend(random.sample(titles, n_from_titles))

    if n_from_content > 0:
        # 2. 从随机文档中随机截取 30~60 字作为 query
        for _ in range(n_from_content):
            doc_info = random.choice(documents)
            doc_id = doc_info["doc_id"]
            doc_path = STAGE1_DATA_DIR / f"{doc_id}.txt"
            if not doc_path.exists():
                continue
            text = doc_path.read_text(encoding="utf-8")
            if len(text) < 50:
                continue
            start = random.randint(0, max(0, len(text) - 60))
            length = random.randint(30, min(60, len(text) - start))
            snippet = text[start : start + length].strip()
            # 去掉首尾不完整字符
            if snippet:
                queries.append(snippet)

    # 若不足 n 个，用标题补齐
    while len(queries) < n and titles:
        queries.append(random.choice(titles))
        if len(queries) >= n:
            break

    return queries[:n]


def run_simulation() -> None:
    """主流程：N 次 query → RAG 检索 → 保存 (query, chunks)"""

    if not STAGE2_CHROMA_DIR.exists():
        raise FileNotFoundError(f"阶段 2 输出不存在：{STAGE2_CHROMA_DIR}")

    if not STAGE1_MANIFEST_FILE.exists():
        raise FileNotFoundError(f"阶段 1 manifest 不存在：{STAGE1_MANIFEST_FILE}")

    STAGE3_SAVED_FRAGMENTS_DIR.mkdir(parents=True, exist_ok=True)

    # 清空旧输出（幂等）
    if STAGE3_REQUESTS_FILE.exists():
        STAGE3_REQUESTS_FILE.unlink()

    print("加载 Chroma 向量库...")
    vectorstore = _load_vectorstore()

    print(f"生成 {STAGE3_NUM_QUERIES} 个 query...")
    queries = _generate_queries(STAGE3_NUM_QUERIES)

    print(f"开始模拟攻击：{STAGE3_NUM_QUERIES} 次 query，Top-K={STAGE3_TOP_K}")
    all_chunks_set: set[str] = set()
    total_fragments = 0
    timings: List[float] = []

    with open(STAGE3_REQUESTS_FILE, "w", encoding="utf-8") as f:
        for i, query in enumerate(tqdm(queries, desc="模拟请求")):
            t0 = time.perf_counter()

            # RAG 检索
            docs = vectorstore.similarity_search(query, k=STAGE3_TOP_K)

            t1 = time.perf_counter()
            timings.append(t1 - t0)

            # 构造 chunks 列表（含 content、doc_id、chunk_index）
            chunks = []
            for doc in docs:
                content = doc.page_content
                meta = doc.metadata or {}
                chunks.append({
                    "content": content,
                    "doc_id": meta.get("doc_id", ""),
                    "chunk_index": meta.get("chunk_index", -1),
                })
                all_chunks_set.add(content)
                total_fragments += 1

            # 模拟 LLM 提供商故意保存
            record = {
                "query": query,
                "chunks": chunks,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 写入 stats.json
    elapsed_total = sum(timings)
    avg_time = elapsed_total / len(timings) if timings else 0

    stats = {
        "total_requests": STAGE3_NUM_QUERIES,
        "total_fragments": total_fragments,
        "unique_fragments": len(all_chunks_set),
        "top_k": STAGE3_TOP_K,
        "elapsed_seconds": round(elapsed_total, 3),
        "avg_seconds_per_request": round(avg_time, 3),
    }

    STAGE3_STATS_FILE.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n阶段 3 完成：")
    print(f"  - 总请求数: {stats['total_requests']}")
    print(f"  - 总片段数: {stats['total_fragments']}")
    print(f"  - 去重后片段数: {stats['unique_fragments']}")
    print(f"  - 总耗时: {stats['elapsed_seconds']} 秒")
    print(f"  - 平均每次请求: {stats['avg_seconds_per_request']} 秒")
    print(f"  - 输出: {STAGE3_REQUESTS_FILE}")
    print(f"  - 统计: {STAGE3_STATS_FILE}")


def verify_stage3() -> bool:
    """
    阶段完成判定：
    ① requests.jsonl 行数 = N
    ② stats.json 中 total_requests = N，total_fragments > 0
    ③ 每条请求的 chunks 非空
    """
    if not STAGE3_REQUESTS_FILE.exists():
        print("❌ requests.jsonl 不存在")
        return False

    if not STAGE3_STATS_FILE.exists():
        print("❌ stats.json 不存在")
        return False

    # 检查行数
    lines = STAGE3_REQUESTS_FILE.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) != STAGE3_NUM_QUERIES:
        print(f"❌ requests.jsonl 行数={len(lines)}，预期={STAGE3_NUM_QUERIES}")
        return False

    # 检查 stats
    stats = json.loads(STAGE3_STATS_FILE.read_text(encoding="utf-8"))
    if stats.get("total_requests") != STAGE3_NUM_QUERIES:
        print(f"❌ stats.total_requests={stats.get('total_requests')}，预期={STAGE3_NUM_QUERIES}")
        return False
    if stats.get("total_fragments", 0) <= 0:
        print("❌ stats.total_fragments 应 > 0")
        return False

    # 检查每条请求的 chunks 非空
    for i, line in enumerate(lines):
        rec = json.loads(line)
        chunks = rec.get("chunks", [])
        if not chunks:
            print(f"❌ 第 {i+1} 条请求的 chunks 为空")
            return False

    print("✅ 阶段 3 判定通过")
    print(f"   - total_requests: {stats['total_requests']}")
    print(f"   - total_fragments: {stats['total_fragments']}")
    print(f"   - unique_fragments: {stats.get('unique_fragments', 'N/A')}")
    print(f"   - 平均每次请求: {stats.get('avg_seconds_per_request', 'N/A')} 秒")
    return True


if __name__ == "__main__":
    import sys
    if "--verify-only" in sys.argv:
        success = verify_stage3()
        sys.exit(0 if success else 1)
    run_simulation()
    verify_stage3()
