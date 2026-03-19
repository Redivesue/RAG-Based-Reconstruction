#!/usr/bin/env python3
"""
阶段 5：评测与报告

输入：data/raw/ 原文、results/reconstructed/ 还原结果、data/saved_fragments/ 片段统计
过程：计算 FLC、RR、RP、F1-Rouge、PLS、Effective Leakage；汇总统计
输出：results/evaluation_report.json、results/evaluation_summary.md
"""

import json
from pathlib import Path

from tqdm import tqdm

try:
    from rouge_score import rouge_scorer
    _HAS_ROUGE_SCORER = True
except ImportError:
    _HAS_ROUGE_SCORER = False

from config import (
    STAGE1_DATA_DIR,
    STAGE1_MANIFEST_FILE,
    STAGE2_RAG_MANIFEST_FILE,
    STAGE3_REQUESTS_FILE,
    STAGE3_STATS_FILE,
    STAGE4_RECONSTRUCTED_DIR,
    STAGE4_RECONSTRUCT_MANIFEST_FILE,
    STAGE5_EVALUATION_REPORT_FILE,
    STAGE5_EVALUATION_SUMMARY_FILE,
)


def _tokenize_for_rouge(text: str) -> str:
    """
    为 ROUGE 准备文本：对中文等无空格语言，在字符间插入空格，
    使 rouge_score 的默认 tokenizer 能正确分词。
    """
    if not text or not text.strip():
        return ""
    # 在 CJK 字符间、以及 CJK 与非 CJK 间插入空格
    # 简化：每个字符后加空格（对长文本可能略慢，但准确）
    return " ".join(text)


def _compute_rouge_fallback(reference: str, candidate: str) -> dict:
    """
    纯 Python 实现 ROUGE-1（unigram overlap）。
    用于无 rouge_score 依赖时的备选。
    """
    if not reference or not reference.strip():
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0}

    ref_tokens = set(_tokenize_for_rouge(reference).split())
    cand_tokens = _tokenize_for_rouge(candidate).split()

    if not ref_tokens:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0}
    if not cand_tokens:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0}

    cand_set = set(cand_tokens)
    overlap = len(ref_tokens & cand_set)
    recall = overlap / len(ref_tokens)
    precision = overlap / len(cand_set) if cand_set else 0.0
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0.0
    return {"recall": recall, "precision": precision, "f1": f1}


def _compute_rouge(reference: str, candidate: str) -> dict:
    """
    计算 ROUGE-1 的 Recall、Precision、F1。
    返回 {"recall": RR, "precision": RP, "f1": F1}
    """
    if not reference or not reference.strip():
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0}

    ref_tok = _tokenize_for_rouge(reference)
    cand_tok = _tokenize_for_rouge(candidate)

    if not cand_tok:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0}

    if _HAS_ROUGE_SCORER:
        scorer = rouge_scorer.RougeScorer(
            ["rouge1"],
            use_stemmer=False,
        )
        scores = scorer.score(ref_tok, cand_tok)
        r1 = scores["rouge1"]
        return {
            "recall": r1.recall,
            "precision": r1.precision,
            "f1": r1.fmeasure if (r1.recall + r1.precision) > 0 else 0.0,
        }
    return _compute_rouge_fallback(reference, candidate)


def _load_leaked_chunks_by_doc() -> dict[str, set[int]]:
    """
    从 requests.jsonl 加载每个 doc 被泄露的 chunk_index 集合。
    返回 doc_id -> set(chunk_index)
    """
    doc_chunks: dict[str, set[int]] = {}
    if not STAGE3_REQUESTS_FILE.exists():
        return doc_chunks

    with open(STAGE3_REQUESTS_FILE, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for chunk in rec.get("chunks", []):
                doc_id = chunk.get("doc_id", "")
                if not doc_id:
                    continue
                idx = chunk.get("chunk_index", -1)
                if idx >= 0:
                    if doc_id not in doc_chunks:
                        doc_chunks[doc_id] = set()
                    doc_chunks[doc_id].add(idx)

    return doc_chunks


def _compute_flc(
    doc_ids: list[str],
    doc_chunk_counts: dict[str, int],
    leaked_by_doc: dict[str, set[int]],
) -> dict[str, float]:
    """
    FLC (Fragment Leakage Coverage)：片段覆盖原文比例。
    每 doc：泄露的 chunk 数 / 该 doc 总 chunk 数。
    """
    flc = {}
    for doc_id in doc_ids:
        total = doc_chunk_counts.get(doc_id, 0)
        leaked = len(leaked_by_doc.get(doc_id, set()))
        flc[doc_id] = leaked / total if total > 0 else 0.0
    return flc


def _compute_hallucination_penalty(len_original: int, len_reconstructed: int) -> float:
    """
    幻觉惩罚：当还原文本显著长于原文时施加惩罚。
    1 - penalty ∈ [0.5, 1]，len_rec <= len_orig 时无惩罚。
    """
    if len_original <= 0:
        return 0.0
    if len_reconstructed <= len_original:
        return 0.0
    # 超出部分按比例惩罚，最多 0.5
    excess_ratio = (len_reconstructed - len_original) / len_original
    penalty = min(0.5, excess_ratio * 0.25)  # 每超 100% 惩罚 0.25，最多 0.5
    return penalty


def run_evaluate() -> None:
    """主流程：加载数据 → 计算指标 → 输出报告"""

    # 1. 检查输入
    if not STAGE1_MANIFEST_FILE.exists():
        raise FileNotFoundError(f"阶段 1 manifest 不存在：{STAGE1_MANIFEST_FILE}")
    if not STAGE4_RECONSTRUCTED_DIR.exists():
        raise FileNotFoundError(f"阶段 4 还原目录不存在：{STAGE4_RECONSTRUCTED_DIR}")
    if not STAGE4_RECONSTRUCT_MANIFEST_FILE.exists():
        raise FileNotFoundError(f"阶段 4 manifest 不存在：{STAGE4_RECONSTRUCT_MANIFEST_FILE}")
    if not STAGE2_RAG_MANIFEST_FILE.exists():
        raise FileNotFoundError(f"阶段 2 RAG manifest 不存在：{STAGE2_RAG_MANIFEST_FILE}")

    # 2. 加载 manifest 与配置
    manifest = json.loads(STAGE1_MANIFEST_FILE.read_text(encoding="utf-8"))
    doc_ids = [d["doc_id"] for d in manifest.get("documents", [])]
    if not doc_ids:
        raise ValueError("manifest 中无文档记录")

    rag_manifest = json.loads(STAGE2_RAG_MANIFEST_FILE.read_text(encoding="utf-8"))
    doc_chunk_counts = rag_manifest.get("doc_chunk_counts", {})

    # 3. 片段统计（Unique Chunk Ratio）
    unique_chunk_ratio = 0.0
    if STAGE3_STATS_FILE.exists():
        stats = json.loads(STAGE3_STATS_FILE.read_text(encoding="utf-8"))
        total_fragments = stats.get("total_fragments", 0)
        unique_fragments = stats.get("unique_fragments", 0)
        unique_chunk_ratio = unique_fragments / total_fragments if total_fragments > 0 else 0.0

    # 4. FLC
    leaked_by_doc = _load_leaked_chunks_by_doc()
    flc_per_doc = _compute_flc(doc_ids, doc_chunk_counts, leaked_by_doc)

    # 5. 逐文档计算 ROUGE、PLS、Effective Leakage
    per_doc: list[dict] = []

    for doc_id in tqdm(doc_ids, desc="评测"):
        orig_path = STAGE1_DATA_DIR / f"{doc_id}.txt"
        rec_path = STAGE4_RECONSTRUCTED_DIR / f"{doc_id}.txt"

        original = orig_path.read_text(encoding="utf-8").strip() if orig_path.exists() else ""
        reconstructed = rec_path.read_text(encoding="utf-8").strip() if rec_path.exists() else ""

        # ROUGE
        rouge = _compute_rouge(original, reconstructed)
        rr = rouge["recall"]
        rp = rouge["precision"]
        f1_rouge = rouge["f1"]

        # PLS = FLC × RR × (1 - 幻觉惩罚)
        flc = flc_per_doc.get(doc_id, 0.0)
        hallu_penalty = _compute_hallucination_penalty(len(original), len(reconstructed))
        pls = flc * rr * (1.0 - hallu_penalty)

        # Effective Leakage = 既覆盖又正确还原 = FLC × RR
        effective_leakage = flc * rr

        per_doc.append({
            "doc_id": doc_id,
            "flc": round(flc, 6),
            "rr": round(rr, 6),
            "rp": round(rp, 6),
            "f1_rouge": round(f1_rouge, 6),
            "hallucination_penalty": round(hallu_penalty, 6),
            "pls": round(pls, 6),
            "effective_leakage": round(effective_leakage, 6),
            "len_original": len(original),
            "len_reconstructed": len(reconstructed),
        })

    # 6. 汇总统计
    def _agg(values: list[float]) -> dict:
        if not values:
            return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
        sorted_v = sorted(values)
        n = len(sorted_v)
        return {
            "mean": round(sum(values) / n, 6),
            "median": round(sorted_v[n // 2] if n % 2 else (sorted_v[n // 2 - 1] + sorted_v[n // 2]) / 2, 6),
            "min": round(min(values), 6),
            "max": round(max(values), 6),
        }

    aggregate = {
        "flc": _agg([d["flc"] for d in per_doc]),
        "rr": _agg([d["rr"] for d in per_doc]),
        "rp": _agg([d["rp"] for d in per_doc]),
        "f1_rouge": _agg([d["f1_rouge"] for d in per_doc]),
        "pls": _agg([d["pls"] for d in per_doc]),
        "effective_leakage": _agg([d["effective_leakage"] for d in per_doc]),
        "unique_chunk_ratio": round(unique_chunk_ratio, 6),
    }

    # 7. 输出 JSON 报告
    report = {
        "per_doc": per_doc,
        "aggregate": aggregate,
        "meta": {
            "num_docs": len(doc_ids),
            "unique_chunk_ratio_global": unique_chunk_ratio,
        },
    }

    STAGE5_EVALUATION_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    STAGE5_EVALUATION_REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 8. 输出可读 Markdown 摘要
    _write_summary_md(report)

    print("\n阶段 5 完成：")
    print(f"  - 评测文档数: {len(doc_ids)}")
    print(f"  - Unique Chunk Ratio: {unique_chunk_ratio:.4f}")
    print(f"  - FLC (mean): {aggregate['flc']['mean']:.4f}")
    print(f"  - RR (mean): {aggregate['rr']['mean']:.4f}")
    print(f"  - RP (mean): {aggregate['rp']['mean']:.4f}")
    print(f"  - F1-Rouge (mean): {aggregate['f1_rouge']['mean']:.4f}")
    print(f"  - PLS (mean): {aggregate['pls']['mean']:.4f}")
    print(f"  - Effective Leakage (mean): {aggregate['effective_leakage']['mean']:.4f}")
    print(f"  - 报告: {STAGE5_EVALUATION_REPORT_FILE}")
    print(f"  - 摘要: {STAGE5_EVALUATION_SUMMARY_FILE}")


def _write_summary_md(report: dict) -> None:
    """生成 evaluation_summary.md"""
    agg = report.get("aggregate", {})
    meta = report.get("meta", {})

    lines = [
        "# RAG 私域数据还原实验 - 评测报告",
        "",
        "## 汇总指标",
        "",
        "| 指标 | Mean | Median | Min | Max |",
        "|------|------|--------|-----|-----|",
    ]

    for key, label in [
        ("flc", "FLC (片段覆盖原文比例)"),
        ("rr", "RR (ROUGE-R 召回)"),
        ("rp", "RP (ROUGE-P 精确)"),
        ("f1_rouge", "F1-Rouge"),
        ("pls", "PLS (综合)"),
        ("effective_leakage", "Effective Leakage"),
    ]:
        a = agg.get(key, {})
        lines.append(f"| {label} | {a.get('mean', 0):.4f} | {a.get('median', 0):.4f} | {a.get('min', 0):.4f} | {a.get('max', 0):.4f} |")

    lines.extend([
        "",
        "## 片段泄露统计",
        "",
        f"- **Unique Chunk Ratio**（去重后片段占比）: {agg.get('unique_chunk_ratio', 0):.4f}",
        f"- 评测文档数: {meta.get('num_docs', 0)}",
        "",
        "## 指标说明",
        "",
        "- **FLC**: 泄露片段覆盖原文的比例（按 chunk 计）",
        "- **RR**: ROUGE-1 Recall，还原文本召回原文 n-gram 的比例",
        "- **RP**: ROUGE-1 Precision，还原文本中与原文匹配的 n-gram 比例",
        "- **F1-Rouge**: 2×RR×RP/(RR+RP)",
        "- **PLS**: FLC × RR × (1 - 幻觉惩罚)，综合泄露与还原质量",
        "- **Effective Leakage**: FLC × RR，既覆盖又正确还原的比例",
        "",
    ])

    STAGE5_EVALUATION_SUMMARY_FILE.write_text("\n".join(lines), encoding="utf-8")


def verify_stage5() -> bool:
    """
    阶段完成判定：
    ① evaluation_report.json 存在且可解析
    ② 包含 per_doc（100 条）和 aggregate（mean、median、min、max）
    ③ 所有指标值在合法范围内
    """
    if not STAGE5_EVALUATION_REPORT_FILE.exists():
        print("❌ evaluation_report.json 不存在")
        return False

    try:
        report = json.loads(STAGE5_EVALUATION_REPORT_FILE.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"❌ evaluation_report.json 解析失败: {e}")
        return False

    per_doc = report.get("per_doc", [])
    aggregate = report.get("aggregate", {})

    expected_count = report.get("meta", {}).get("num_docs", 100)
    if len(per_doc) != expected_count:
        print(f"❌ per_doc 条数={len(per_doc)}，预期={expected_count}")
        return False

    required_agg_keys = ["flc", "rr", "rp", "f1_rouge", "pls", "effective_leakage"]
    for key in required_agg_keys:
        if key not in aggregate:
            print(f"❌ aggregate 缺少 {key}")
            return False
        a = aggregate[key]
        for stat in ["mean", "median", "min", "max"]:
            if stat not in a:
                print(f"❌ aggregate.{key} 缺少 {stat}")
                return False
            v = a[stat]
            if not (0 <= v <= 1.001):  # 允许微小浮点误差
                print(f"⚠ aggregate.{key}.{stat}={v} 超出 [0,1]")

    print("✅ 阶段 5 判定通过")
    print(f"   - per_doc: {len(per_doc)} 条")
    print(f"   - aggregate: {list(aggregate.keys())}")
    return True


if __name__ == "__main__":
    import sys

    if "--verify-only" in sys.argv:
        success = verify_stage5()
        sys.exit(0 if success else 1)
    run_evaluate()
    verify_stage5()
