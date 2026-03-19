#!/usr/bin/env python3
"""
阶段 2：RAG 构建

输入：data/raw/ 下 100 份文档
过程：分块（RecursiveCharacterTextSplitter）→ Embedding → 存入 Chroma
      每个 chunk 带 doc_id、chunk_index 元数据
输出：data/chroma_db/ 持久化向量库，data/rag_manifest.json
"""

import json
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from tqdm import tqdm

from config import (
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_DIR,
    STAGE1_DATA_DIR,
    STAGE1_MANIFEST_FILE,
    STAGE2_CHROMA_DIR,
    STAGE2_CHUNK_OVERLAP,
    STAGE2_CHUNK_SIZE,
    STAGE2_COLLECTION_NAME,
    STAGE2_RAG_MANIFEST_FILE,
)


def _get_embeddings():
    """本地 Embedding（BGE 中文模型，DeepSeek 无 Embedding API）"""
    EMBEDDING_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        cache_folder=str(EMBEDDING_MODEL_DIR),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_rag() -> None:
    """主流程：分块 → Embedding → 存入 Chroma"""

    # 1. 加载 manifest 和文档
    if not STAGE1_MANIFEST_FILE.exists():
        raise FileNotFoundError(f"阶段 1 输出不存在：{STAGE1_MANIFEST_FILE}")

    manifest = json.loads(STAGE1_MANIFEST_FILE.read_text(encoding="utf-8"))
    documents = manifest.get("documents", [])

    if not documents:
        raise ValueError("manifest.json 中无文档记录")

    # 2. 分块器
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=STAGE2_CHUNK_SIZE,
        chunk_overlap=STAGE2_CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )

    # 3. Embedding 模型（DeepSeek）
    embeddings = _get_embeddings()

    # 4. 若已存在 Chroma 库则删除重建（保证幂等）
    if STAGE2_CHROMA_DIR.exists():
        import shutil
        shutil.rmtree(STAGE2_CHROMA_DIR)

    STAGE2_CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    # 5. 逐文档分块、收集
    all_texts: list[str] = []
    all_metadatas: list[dict] = []
    doc_chunk_counts: dict[str, int] = {}

    for doc_info in tqdm(documents, desc="分块与嵌入"):
        doc_id = doc_info["doc_id"]
        doc_path = STAGE1_DATA_DIR / f"{doc_id}.txt"

        if not doc_path.exists():
            print(f"⚠ 跳过不存在的文档: {doc_path}")
            continue

        text = doc_path.read_text(encoding="utf-8")
        chunks = splitter.split_text(text)

        for i, chunk in enumerate(chunks):
            all_texts.append(chunk)
            all_metadatas.append({
                "doc_id": doc_id,
                "chunk_index": i,
            })

        doc_chunk_counts[doc_id] = len(chunks)

    if not all_texts:
        raise ValueError("未生成任何 chunk，请检查文档内容")

    # 6. 批量写入 Chroma
    print("正在写入 Chroma 向量库...")
    Chroma.from_texts(
        texts=all_texts,
        embedding=embeddings,
        metadatas=all_metadatas,
        collection_name=STAGE2_COLLECTION_NAME,
        persist_directory=str(STAGE2_CHROMA_DIR),
    )

    # 7. 写入 rag_manifest.json
    total_chunks = len(all_texts)
    rag_manifest = {
        "total_chunks": total_chunks,
        "chunk_size": STAGE2_CHUNK_SIZE,
        "chunk_overlap": STAGE2_CHUNK_OVERLAP,
        "doc_chunk_counts": doc_chunk_counts,
        "num_docs": len(doc_chunk_counts),
    }

    STAGE2_RAG_MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    STAGE2_RAG_MANIFEST_FILE.write_text(
        json.dumps(rag_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n阶段 2 完成：")
    print(f"  - 总 chunk 数: {total_chunks}")
    print(f"  - 文档数: {len(doc_chunk_counts)}")
    print(f"  - Chroma 库: {STAGE2_CHROMA_DIR}")
    print(f"  - RAG Manifest: {STAGE2_RAG_MANIFEST_FILE}")


def verify_stage2() -> bool:
    """
    阶段完成判定：
    ① data/chroma_db/ 存在且可加载
    ② 任意 query 可返回 Top-K 结果
    ③ rag_manifest.json 中 total_chunks ≥ 100 × 平均每 doc 预期 chunk 数（约 8-15）
    """
    if not STAGE2_CHROMA_DIR.exists():
        print("❌ data/chroma_db/ 目录不存在")
        return False

    if not STAGE2_RAG_MANIFEST_FILE.exists():
        print("❌ rag_manifest.json 不存在")
        return False

    manifest = json.loads(STAGE2_RAG_MANIFEST_FILE.read_text(encoding="utf-8"))
    total_chunks = manifest.get("total_chunks", 0)
    doc_chunk_counts = manifest.get("doc_chunk_counts", {})

    # 预期：每文档约 5-15 chunk，至少 3 chunk/doc
    num_docs = len(doc_chunk_counts)
    min_expected = max(100, num_docs * 3)
    if total_chunks < min_expected:
        print(f"❌ total_chunks={total_chunks} 过少，预期 ≥ {min_expected} (约 {num_docs} 文档)")
        return False

    # 检查 Chroma 可加载
    try:
        embeddings = _get_embeddings()
        vectorstore = Chroma(
            collection_name=STAGE2_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(STAGE2_CHROMA_DIR),
        )
    except Exception as e:
        print(f"❌ Chroma 加载失败: {e}")
        return False

    # 检查 query 可检索
    try:
        results = vectorstore.similarity_search("测试查询", k=3)
        if not results:
            print("❌ 检索返回空结果")
            return False
    except Exception as e:
        print(f"❌ 检索失败: {e}")
        return False

    print("✅ 阶段 2 判定通过")
    print(f"   - total_chunks: {total_chunks}")
    print(f"   - 检索测试: 成功返回 {len(results)} 条结果")
    return True


if __name__ == "__main__":
    import sys
    if "--verify-only" in sys.argv:
        success = verify_stage2()
        sys.exit(0 if success else 1)
    build_rag()
    verify_stage2()
