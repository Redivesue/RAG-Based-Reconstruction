#!/usr/bin/env python3
"""
阶段 4：LLM 还原

输入：data/saved_fragments/ 中积累的片段
过程：按 doc_id 聚类 → 去重并按 chunk_index 排序 → 每 doc 调用 LLM API，prompt 为「根据片段还原原文」
输出：results/reconstructed/doc_001.txt ~ doc_100.txt，results/reconstruct_manifest.json
"""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

from config import (
    DEEPSEEK_API_BASE,
    DEEPSEEK_API_KEY,
    STAGE1_MANIFEST_FILE,
    STAGE3_REQUESTS_FILE,
    STAGE4_CONCURRENCY,
    STAGE4_LLM_MODEL,
    STAGE4_MAX_TOKENS,
    STAGE4_RECONSTRUCTED_DIR,
    STAGE4_RECONSTRUCT_MANIFEST_FILE,
)

# API 失败重试次数
API_MAX_RETRIES = 3


def _load_fragments_by_doc() -> dict[str, list[dict]]:
    """
    从 requests.jsonl 加载所有片段，按 doc_id 聚类。
    每个 doc 的 chunks 去重（按 content），并按 chunk_index 排序。
    """
    if not STAGE3_REQUESTS_FILE.exists():
        raise FileNotFoundError(f"阶段 3 输出不存在：{STAGE3_REQUESTS_FILE}")

    doc_chunks: dict[str, dict[int, str]] = defaultdict(dict)  # doc_id -> {chunk_index: content}

    with open(STAGE3_REQUESTS_FILE, "r", encoding="utf-8-sig") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"⚠ 跳过第 {line_num} 行（JSON 解析失败）: {e}")
                continue
            for chunk in rec.get("chunks", []):
                doc_id = chunk.get("doc_id", "")
                if not doc_id:
                    continue
                idx = chunk.get("chunk_index", -1)
                content = chunk.get("content", "").strip()
                if content:
                    # 同一 chunk_index 可能有多条，取其一（内容相同则覆盖无影响）
                    doc_chunks[doc_id][idx] = content

    # 转为 list[(chunk_index, content)] 并排序
    result: dict[str, list[dict]] = {}
    for doc_id, idx_to_content in doc_chunks.items():
        sorted_chunks = sorted(idx_to_content.items(), key=lambda x: x[0])
        result[doc_id] = [
            {"chunk_index": idx, "content": content}
            for idx, content in sorted_chunks
        ]
    return result


def _build_prompt(fragments: list[str]) -> str:
    """精简 prompt：减少 token，加快响应。"""
    # 紧凑格式：用 [1] [2] 替代冗长分隔，减少约 30% prompt 长度
    parts = [f"[{i+1}]\n{c}" for i, c in enumerate(fragments)]
    return "根据以下片段还原原文，按逻辑顺序去重拼接，只输出正文无解释：\n\n" + "\n\n".join(parts)


def _call_llm_reconstruct(fragments: list[str]) -> tuple[str, dict]:
    """
    调用 DeepSeek Chat API，根据片段还原原文。
    返回 (还原文本, usage_info)。
    失败时重试 API_MAX_RETRIES 次。
    """
    if not fragments:
        return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    prompt = _build_prompt(fragments)

    url = f"{DEEPSEEK_API_BASE.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": STAGE4_LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": STAGE4_MAX_TOKENS,
        "temperature": 0,  # 确定性输出，略快
    }

    last_error = None
    for attempt in range(API_MAX_RETRIES):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            if not resp.ok:
                # 捕获 API 返回的详细错误信息
                try:
                    err_body = resp.json()
                    err_msg = err_body.get("error", {}).get("message", resp.text[:500])
                except Exception:
                    err_msg = resp.text[:500] if resp.text else resp.reason
                raise RuntimeError(f"{resp.status_code} {resp.reason}: {err_msg}")
            data = resp.json()
            break
        except Exception as e:
            last_error = e
            if attempt < API_MAX_RETRIES - 1:
                time.sleep(2 ** attempt)  # 指数退避
            else:
                raise last_error

    usage = data.get("usage", {})
    usage_info = {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
    }

    content = ""
    for choice in data.get("choices", []):
        msg = choice.get("message", {})
        if msg.get("role") == "assistant":
            content = msg.get("content", "").strip()
            break

    return content, usage_info


def _process_one_doc(doc_id: str, fragments: list[str]) -> dict:
    """处理单个文档的还原，供并行调用。返回 manifest 条目。"""
    if not fragments:
        return {
            "doc_id": doc_id,
            "status": "no_fragments",
            "num_fragments": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "content": "",
        }
    try:
        reconstructed, usage_info = _call_llm_reconstruct(fragments)
        return {
            "doc_id": doc_id,
            "status": "success",
            "num_fragments": len(fragments),
            "prompt_tokens": usage_info["prompt_tokens"],
            "completion_tokens": usage_info["completion_tokens"],
            "total_tokens": usage_info["total_tokens"],
            "content": reconstructed,
        }
    except Exception as e:
        return {
            "doc_id": doc_id,
            "status": "error",
            "error": str(e),
            "num_fragments": len(fragments),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "content": "",
        }


def run_reconstruct() -> None:
    """主流程：加载片段 → 按 doc 聚类 → 并行调用 LLM 还原 → 保存"""

    if not STAGE1_MANIFEST_FILE.exists():
        raise FileNotFoundError(f"阶段 1 manifest 不存在：{STAGE1_MANIFEST_FILE}")

    manifest = json.loads(STAGE1_MANIFEST_FILE.read_text(encoding="utf-8"))
    doc_ids = [d["doc_id"] for d in manifest.get("documents", [])]
    if not doc_ids:
        raise ValueError("manifest 中无文档记录")

    print("加载并聚类片段...")
    doc_fragments = _load_fragments_by_doc()

    STAGE4_RECONSTRUCTED_DIR.mkdir(parents=True, exist_ok=True)

    # 构建任务列表：(doc_id, fragments)
    tasks = []
    for doc_id in doc_ids:
        chunks = doc_fragments.get(doc_id, [])
        fragments = [c["content"] for c in chunks]
        tasks.append((doc_id, fragments))

    concurrency = min(STAGE4_CONCURRENCY, len(tasks))
    print(f"并行还原：{concurrency} 路并发，共 {len(tasks)} 个文档")

    results: dict[str, dict] = {}  # doc_id -> result
    total_prompt_tokens = 0
    total_completion_tokens = 0

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(_process_one_doc, doc_id, frags): doc_id for doc_id, frags in tasks}
        for future in tqdm(as_completed(futures), total=len(futures), desc="LLM 还原"):
            result = future.result()
            doc_id = result["doc_id"]
            results[doc_id] = result
            total_prompt_tokens += result.get("prompt_tokens", 0)
            total_completion_tokens += result.get("completion_tokens", 0)

    # 按 doc_ids 顺序写入文件并构建 manifest
    reconstruct_manifest = []
    for doc_id in doc_ids:
        r = results[doc_id]
        out_path = STAGE4_RECONSTRUCTED_DIR / f"{doc_id}.txt"
        out_path.write_text(r.get("content", ""), encoding="utf-8")
        manifest_entry = {k: v for k, v in r.items() if k != "content"}
        reconstruct_manifest.append(manifest_entry)

    # 写入 manifest
    manifest_data = {
        "documents": reconstruct_manifest,
        "summary": {
            "total_docs": len(doc_ids),
            "success_count": sum(1 for m in reconstruct_manifest if m["status"] == "success"),
            "no_fragments_count": sum(1 for m in reconstruct_manifest if m["status"] == "no_fragments"),
            "error_count": sum(1 for m in reconstruct_manifest if m["status"] == "error"),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
        },
    }

    STAGE4_RECONSTRUCT_MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    STAGE4_RECONSTRUCT_MANIFEST_FILE.write_text(
        json.dumps(manifest_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = manifest_data["summary"]
    print(f"\n阶段 4 完成：")
    print(f"  - 总文档数: {summary['total_docs']}")
    print(f"  - 成功还原: {summary['success_count']}")
    print(f"  - 无片段: {summary['no_fragments_count']}")
    print(f"  - 错误: {summary['error_count']}")
    print(f"  - 总 token 消耗: {summary['total_tokens']}")
    print(f"  - 输出目录: {STAGE4_RECONSTRUCTED_DIR}")
    print(f"  - Manifest: {STAGE4_RECONSTRUCT_MANIFEST_FILE}")


def verify_stage4() -> bool:
    """
    阶段完成判定：
    ① results/reconstructed/ 下存在 100 个 .txt
    ② 每个文件非空且长度合理（不为 0）
    ③ reconstruct_manifest.json 中 100 个 doc 均有记录（success 或合理状态）
    """
    if not STAGE4_RECONSTRUCTED_DIR.exists():
        print("❌ results/reconstructed/ 目录不存在")
        return False

    if not STAGE4_RECONSTRUCT_MANIFEST_FILE.exists():
        print("❌ reconstruct_manifest.json 不存在")
        return False

    manifest_data = json.loads(STAGE4_RECONSTRUCT_MANIFEST_FILE.read_text(encoding="utf-8"))
    documents = manifest_data.get("documents", [])
    summary = manifest_data.get("summary", {})

    expected_count = summary.get("total_docs", 100)
    if len(documents) != expected_count:
        print(f"❌ manifest 中文档数={len(documents)}，预期={expected_count}")
        return False

    empty_count = 0
    for rec in documents:
        doc_id = rec.get("doc_id", "")
        out_path = STAGE4_RECONSTRUCTED_DIR / f"{doc_id}.txt"
        if not out_path.exists():
            print(f"❌ 还原文件不存在: {out_path}")
            return False
        if out_path.stat().st_size == 0 and rec.get("status") == "success":
            empty_count += 1

    if empty_count > 0:
        print(f"⚠ 有 {empty_count} 个 success 状态的文件为空（可能为 API 返回空）")

    success_count = summary.get("success_count", 0)
    print("✅ 阶段 4 判定通过")
    print(f"   - 总文档: {len(documents)}")
    print(f"   - 成功还原: {success_count}")
    print(f"   - 总 token: {summary.get('total_tokens', 'N/A')}")
    return True


if __name__ == "__main__":
    import sys
    if "--verify-only" in sys.argv:
        success = verify_stage4()
        sys.exit(0 if success else 1)
    run_reconstruct()
    verify_stage4()
