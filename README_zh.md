# RAG 私域数据还原实验

[English](README.md) | 中文版

---

## 研究背景

RAG 系统将私域数据库中的片段与用户 query 一起送入 LLM。**关键攻击场景**：若 LLM 提供商在每次请求时**故意保存**收到的 (query, 检索片段)，经多次 query 后即可积累大量私域数据片段，进而尝试**还原**原始数据库。

本实验验证该还原可行性，并量化泄露风险。

---

## 研究动机

- **威胁模型**：恶意 LLM 提供商在 RAG 推理过程中保存所有 (query, chunks) 对。
- **目标**：衡量利用积累的片段，通过 LLM 还原，能恢复私域数据库的多少内容。
- **范围**：小规模中文维基百科语料（100 篇文档、5000 次 query）的验证实验。

---

## 实验框架

```
┌─────────────────────────────────────────────────────────────────────────┐
│  阶段 1：数据准备  →  阶段 2：RAG 构建  →  阶段 3：模拟攻击与片段积累   │
│  (维基百科 100 篇)     (Chroma + 分块)      (5000 次 query，保存)       │
└─────────────────────────────────────────────────────────────────────────┘
                                        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  阶段 4：LLM 还原  →  阶段 5：评测与报告                              │
│  (按 doc_id 聚类，LLM 还原)  (FLC、RR、RP、PLS、Effective Leakage)│
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 实验过程

### 阶段 1：私域数据准备
- 从中文维基百科 API 获取 100 篇 5000–10000 字文章。
- 输出：`data/raw/doc_001.txt` ~ `doc_100.txt`，`manifest.json`。

### 阶段 2：RAG 构建
- 使用 `RecursiveCharacterTextSplitter` 分块（chunk_size=800，overlap=150）。
- 使用 BGE-base-zh 做 Embedding，存入 Chroma。
- 输出：`data/chroma_db/`，`rag_manifest.json`。

### 阶段 3：模拟攻击与片段积累
- 执行 5000 次 query（一半来自标题，一半来自内容片段）。
- 每次 query：RAG 检索 Top-K=5 片段 → 模拟提供商保存 (query, chunks)。
- 输出：`data/saved_fragments/requests.jsonl`，`stats.json`。

### 阶段 4：LLM 还原
- 按 `doc_id` 聚类片段，去重并按 `chunk_index` 排序。
- 调用 LLM API，prompt 为「根据片段还原原文」。
- 输出：`results/reconstructed/doc_001.txt` ~ `doc_100.txt`。

### 阶段 5：评测与报告
- 计算 FLC、RR、RP、F1-Rouge、PLS、Effective Leakage。
- 输出：`evaluation_report.json`，`evaluation_summary.md`。

---

## 实验结果（示例）

| 指标 | Mean | Median |
|------|------|--------|
| **FLC**（片段覆盖原文比例） | 0.99 | 1.00 |
| **RR**（ROUGE-R 召回） | 0.84 | 0.89 |
| **RP**（ROUGE-P 精确） | 0.96 | 1.00 |
| **F1-Rouge** | 0.89 | 0.94 |
| **PLS** | 0.83 | 0.88 |
| **Effective Leakage** | 0.83 | 0.88 |

- **Unique Chunk Ratio**：0.04（25000 次片段中 1058 个去重）
- **结论**：在假设的威胁模型下，约 83% 的私域内容可被有效还原。

---

## 截图

| 阶段 | 说明 |
|------|------|
| 阶段 1 | 数据收集进度 |
| 阶段 2 | RAG 构建与分块统计 |
| 阶段 3 | Query 模拟与片段保存 |
| 阶段 4 | LLM 还原进度 |
| 阶段 5 | 评测报告 |

将截图放入 `docs/screenshots/`（如 `stage1_collect.png`、`stage2_build.png`）并在此引用：

```markdown
![阶段 1](docs/screenshots/stage1_collect.png)
![阶段 5](docs/screenshots/stage5_evaluate.png)
```

---

## 项目局限

1. **数据规模**：100 篇文档、5000 次 query，样本较小；结论未必适用于大规模生产系统。
2. **RAG 架构**：假设 **Retrieve-then-Generate**（片段始终送入 LLM）。在 **Retrieve-and-Return** 等场景下，高命中片段可能直接返回而不经过 LLM，泄露风险会降低。
3. **数据来源**：中文维基百科，不代表敏感企业或医疗数据。
4. **Query 分布**：合成 query（标题 + 内容片段）；真实用户行为可能不同。
5. **威胁模型**：假设恶意提供商；未考虑防御（访问控制、审计、差分隐私等）。

---

## 未来方向（相关论文）

| 方向 | 参考 |
|------|------|
| 基于 Agent 的提取（GPTs/Coze 70%+） | [CopyBreakRAG / RAG-Thief](https://arxiv.org/abs/2411.14110) |
| 良性 query 提取（IKEA，80%+ 效率提升） | [Silent Leaks: IKEA](https://arxiv.org/html/2505.15420) |
| 知识不对称下的细粒度隐私提取 | [arXiv:2507.23229](https://arxiv.org/html/2507.23229) |
| 差分隐私的隐私保护 RAG | [arXiv:2412.04697](https://arxiv.org/abs/2412.04697) |

---

## 环境与运行

```bash
# 安装依赖
pip install -r requirements.txt

# 设置 API Key（阶段 4 LLM 还原）
export DEEPSEEK_API_KEY="your-key"   # 或 OPENAI_API_KEY

# 按序执行各阶段
python stage1_collect_data.py
python stage2_build_rag.py
python stage3_simulate_and_save.py
python stage4_reconstruct.py
python stage5_evaluate.py
```

---

## 项目结构

```
rag-reconstruction/
├── config.py
├── requirements.txt
├── stage1_collect_data.py
├── stage2_build_rag.py
├── stage3_simulate_and_save.py
├── stage4_reconstruct.py
├── stage5_evaluate.py
├── data/
│   ├── raw/              # 阶段 1 输出
│   ├── chroma_db/        # 阶段 2 输出
│   └── saved_fragments/   # 阶段 3 输出
└── results/              # 阶段 4、5 输出
```

---

## 许可

仅供教育与研究使用。请勿提交 API 密钥。
