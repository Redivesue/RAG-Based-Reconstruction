#!/usr/bin/env python3
"""
阶段 1：私域数据准备

从中文维基百科 API 获取 100 篇 5000-10000 字文章，清洗并保存。
输出：data/raw/doc_001.txt ~ doc_100.txt，data/raw/manifest.json
"""

import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from config import (
    STAGE1_DATA_DIR,
    STAGE1_MANIFEST_FILE,
    STAGE1_MAX_CHARS,
    STAGE1_MIN_CHARS,
    STAGE1_NUM_DOCS,
    WIKI_API_URL,
    WIKI_REQUEST_HEADERS,
)


def fetch_random_titles(limit: int = 50) -> list[str]:
    """从中文维基百科获取随机文章标题列表"""
    params = {
        "action": "query",
        "list": "random",
        "rnnamespace": 0,  # 主命名空间（正文）
        "rnlimit": limit,
        "format": "json",
    }
    resp = requests.get(
        WIKI_API_URL,
        params=params,
        headers=WIKI_REQUEST_HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    titles = [p["title"] for p in data["query"]["random"]]
    return titles


def fetch_page_lengths(titles: list[str]) -> dict[str, int]:
    """批量获取页面字节长度，用于预筛选（避免拉取过短/过长页面）"""
    if not titles:
        return {}
    # API 单次最多 50 个标题
    titles_str = "|".join(titles[:50])
    params = {
        "action": "query",
        "titles": titles_str,
        "prop": "info",
        "format": "json",
        "formatversion": 2,
    }
    try:
        resp = requests.get(
            WIKI_API_URL,
            params=params,
            headers=WIKI_REQUEST_HEADERS,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, KeyError):
        return {}

    result = {}
    for p in data.get("query", {}).get("pages", []):
        title = p.get("title")
        length = p.get("length", 0)
        if title and "missing" not in p:
            result[title] = length
    return result


def fetch_page_content(title: str) -> str | None:
    """
    获取页面正文内容（纯文本）。
    优先使用 Parse API 获取 HTML，再转为纯文本。
    """
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "format": "json",
        "formatversion": 2,
    }
    try:
        resp = requests.get(
            WIKI_API_URL,
            params=params,
            headers=WIKI_REQUEST_HEADERS,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, KeyError):
        return None

    if "parse" not in data or "text" not in data["parse"]:
        return None

    html = data["parse"]["text"]
    soup = BeautifulSoup(html, "html.parser")

    # 移除脚本、样式、引用等
    for tag in soup(["script", "style", "sup", "table"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    text = clean_wiki_text(text)
    return text if text else None


def clean_wiki_text(text: str) -> str:
    """
    清洗维基百科正文：合并多余换行、去除格式噪音，保留文本内容。
    处理：链接断行、[编辑] 导航、LaTeX 公式残骸、引用标记、多余空白。
    """
    if not text or not text.strip():
        return ""

    # 1. 移除 LaTeX 公式块（{\displaystyle ...}），替换为占位
    text = _remove_latex_blocks(text)

    # 2. 移除 [编辑] 导航元素
    text = re.sub(r"\[\s*编辑\s*\]", "", text)

    # 3. 移除单行 "^" 引用标记
    text = re.sub(r"^\s*\^\s*$", "", text, flags=re.MULTILINE)

    # 4. 移除公式中散落的单字符/符号行（如 L、λ、≤、M、F、P 等）
    lines = text.split("\n")
    cleaned_lines: list[str] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if len(stripped) <= 2 and stripped and not _is_content_line(stripped):
            continue
        cleaned_lines.append(line)

    # 5. 按段落重组并合并断行
    text = "\n".join(cleaned_lines)
    paragraphs = re.split(r"\n\s*\n", text)
    result_paras: list[str] = []

    for para in paragraphs:
        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        if not lines:
            continue
        merged = _merge_broken_lines(lines)
        if merged:
            result_paras.append(merged)

    text = "\n\n".join(result_paras)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _remove_latex_blocks(text: str) -> str:
    r"""移除 {\displaystyle ...} 块，支持嵌套花括号"""
    result: list[str] = []
    i = 0
    while i < len(text):
        if text[i : i + 14] == "{\\displaystyle":
            depth, j = 0, i
            while j < len(text):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            result.append("[公式]")
            i = j + 1
        else:
            result.append(text[i])
            i += 1
    return "".join(result)


def _is_content_line(s: str) -> bool:
    """判断是否为有意义的正文行（非公式符号）"""
    if len(s) > 2:
        return True
    # 单字符：先排除公式残骸（= + - , . 及 Unicode 数学符号、纯字母）
    if len(s) <= 2:
        if re.match(r"^[\w\u0370-\u03ff\u0391-\u03ff]+$", s):
            return False
        # 含 ASCII 及全角逗号、句号（公式中常见）
        if re.match(r"^[=+\-,\\.\u00b1\u00d7\u00f7\u2264\u2265\u2212\u221e\u2227\u2228\u2229\u222a\u222b\u2211\u220f\u221a\u03bb\u03bc\u03b1\u03b2\u03b3\u03c3\u0393\u0394\u03a0\u03a3\uff0c\u3002]$", s):
            return False
    # 短句尾标点保留（。！？；、：等，不含单字符的 , .）
    if re.match(r"^[。！？；、：:!?;]+$", s):
        return True
    return True


def _merge_broken_lines(lines: list[str]) -> str:
    """
    合并被错误断开的行。维基链接常导致「词\n的」这类断行，应合并为「词的」。
    """
    if not lines:
        return ""
    if len(lines) == 1:
        return lines[0]

    merged: list[str] = []
    i = 0
    while i < len(lines):
        current = lines[i]
        # 若当前行很短且未以句末结束，且下一行可接续，则合并
        while i + 1 < len(lines) and _should_merge(current, lines[i + 1]):
            current = current + lines[i + 1]
            i += 1
        merged.append(current)
        i += 1

    return "".join(merged)


def _should_merge(curr: str, nxt: str) -> bool:
    """判断 curr 与 nxt 是否应合并为一行（不插入空格）"""
    # 下一行以段落/标题标记开头则不合并
    if re.match(r"^[\[\《\【\（\*\-]|^\d+[\.\)\．\）]", nxt):
        return False
    # 当前行以句末结束则不合并
    if re.search(r"[。！？!?;；]$", curr):
        return False
    # 当前行过短（多为链接断行）且下一行可接续
    if len(curr) <= 20 and nxt:
        return True
    return False


def collect_documents(num_docs: int | None = None) -> None:
    """主流程：收集符合长度要求的文章（默认 100 篇）"""
    num_docs = num_docs or STAGE1_NUM_DOCS
    STAGE1_DATA_DIR.mkdir(parents=True, exist_ok=True)

    collected: list[dict] = []
    seen_titles: set[str] = set()
    batch_size = 50

    # 字节长度预筛选：中文约 3 字节/字，5000字≈15KB，10000字≈30KB
    min_bytes = STAGE1_MIN_CHARS * 2  # 约 10000 字节起
    max_bytes = STAGE1_MAX_CHARS * 4   # 约 40000 字节止

    pbar = tqdm(total=num_docs, desc="收集文档", unit="篇")

    while len(collected) < num_docs:
        titles = fetch_random_titles(limit=batch_size)
        time.sleep(0.3)

        # 批量预筛：只拉取长度在合理范围内的页面
        lengths = fetch_page_lengths(titles)
        time.sleep(0.3)

        candidates = [
            t for t in titles
            if t not in seen_titles and min_bytes <= lengths.get(t, 0) <= max_bytes
        ]

        for title in candidates:
            if len(collected) >= num_docs:
                break
            seen_titles.add(title)

            content = fetch_page_content(title)
            if content is None:
                continue

            char_count = len(content)
            if STAGE1_MIN_CHARS <= char_count <= STAGE1_MAX_CHARS:
                doc_id = f"doc_{len(collected) + 1:03d}"
                out_path = STAGE1_DATA_DIR / f"{doc_id}.txt"

                out_path.write_text(content, encoding="utf-8")

                collected.append({
                    "doc_id": doc_id,
                    "char_count": char_count,
                    "source": f"https://zh.wikipedia.org/wiki/{title.replace(' ', '_')}",
                    "title": title,
                })

                pbar.update(1)
                if len(collected) >= num_docs:
                    break

            time.sleep(0.3)  # 单页请求间隔

    pbar.close()

    manifest = {
        "total_docs": len(collected),
        "min_chars": STAGE1_MIN_CHARS,
        "max_chars": STAGE1_MAX_CHARS,
        "documents": collected,
    }
    STAGE1_MANIFEST_FILE.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n阶段 1 完成：已保存 {len(collected)} 篇文档至 {STAGE1_DATA_DIR}")
    print(f"Manifest 已保存至 {STAGE1_MANIFEST_FILE}")


def verify_stage1() -> bool:
    """
    阶段完成判定：
    ① data/raw/ 下存在 100 个 .txt 文件
    ② manifest.json 中每篇字数 ∈ [5000, 10000]
    """
    if not STAGE1_DATA_DIR.exists():
        print("❌ data/raw/ 目录不存在")
        return False

    txt_files = list(STAGE1_DATA_DIR.glob("doc_*.txt"))
    if len(txt_files) != STAGE1_NUM_DOCS:
        print(f"❌ 应有 {STAGE1_NUM_DOCS} 个 .txt 文件，实际 {len(txt_files)} 个")
        return False

    if not STAGE1_MANIFEST_FILE.exists():
        print("❌ manifest.json 不存在")
        return False

    manifest = json.loads(STAGE1_MANIFEST_FILE.read_text(encoding="utf-8"))
    for doc in manifest.get("documents", []):
        cc = doc.get("char_count", 0)
        if not (STAGE1_MIN_CHARS <= cc <= STAGE1_MAX_CHARS):
            print(f"❌ {doc.get('doc_id')} 字数 {cc} 不在 [5000, 10000] 范围内")
            return False

    print("✅ 阶段 1 判定通过")
    return True


def reclean_existing_files() -> None:
    """对 data/raw/ 下已有文档重新执行文本清洗"""
    if not STAGE1_MANIFEST_FILE.exists():
        print("❌ manifest.json 不存在，无法重清洗")
        return
    manifest = json.loads(STAGE1_MANIFEST_FILE.read_text(encoding="utf-8"))
    for doc in tqdm(manifest.get("documents", []), desc="重清洗文档"):
        path = STAGE1_DATA_DIR / f"{doc['doc_id']}.txt"
        if not path.exists():
            continue
        raw = path.read_text(encoding="utf-8")
        cleaned = clean_wiki_text(raw)
        path.write_text(cleaned, encoding="utf-8")
        doc["char_count"] = len(cleaned)
    manifest["documents"] = manifest.get("documents", [])
    STAGE1_MANIFEST_FILE.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"✅ 已重清洗 {len(manifest['documents'])} 篇文档")


if __name__ == "__main__":
    import sys
    if "--reclean" in sys.argv:
        reclean_existing_files()
    elif "--quick" in sys.argv:
        collect_documents(num_docs=5)
        print("✅ 快速测试完成（未执行完整验证）")
    else:
        collect_documents()
        verify_stage1()
