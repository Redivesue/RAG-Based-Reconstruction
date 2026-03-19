# RAG Private Data Reconstruction Experiment

[中文版](README_zh.md) | English

---

## Background

Retrieval-Augmented Generation (RAG) systems augment LLMs by injecting retrieved chunks from private knowledge bases into prompts. A critical attack scenario: if an LLM provider **deliberately saves** the (query, retrieved chunks) pairs received with each request, they can accumulate a large set of private fragments over many queries and attempt to **reconstruct** the original knowledge base.

This experiment validates the feasibility of such reconstruction and quantifies the leakage risk.

---

## Motivation

- **Threat model**: Malicious LLM provider saves all (query, chunks) pairs sent during RAG inference.
- **Goal**: Measure how much of the private database can be recovered from accumulated fragments using an LLM for reconstruction.
- **Scope**: Proof-of-concept on a small-scale Chinese Wikipedia corpus (100 docs, 5000 queries).

---

## Framework

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Stage 1: Data Collection  →  Stage 2: RAG Build  →  Stage 3: Simulate   │
│  (100 docs from Wikipedia)    (Chroma + chunks)     (5000 queries, save) │
└─────────────────────────────────────────────────────────────────────────┘
                                        ↓
┌─────────────────────────────────────────────────────────────────────────┐
│  Stage 4: LLM Reconstruction  →  Stage 5: Evaluation                   │
│  (Cluster by doc_id, LLM restore)  (FLC, RR, RP, PLS, Effective Leakage)│
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Process

### Stage 1: Data Collection
- Fetch 100 articles (5000–10000 chars each) from Chinese Wikipedia API.
- Output: `data/raw/doc_001.txt` ~ `doc_100.txt`, `manifest.json`.

### Stage 2: RAG Build
- Chunk with `RecursiveCharacterTextSplitter` (chunk_size=800, overlap=150).
- Embed with BGE-base-zh, store in Chroma.
- Output: `data/chroma_db/`, `rag_manifest.json`.

### Stage 3: Simulate Attack & Fragment Accumulation
- Run 5000 queries (half from titles, half from content snippets).
- For each query: RAG retrieves Top-K=5 chunks → simulate provider saving (query, chunks).
- Output: `data/saved_fragments/requests.jsonl`, `stats.json`.

### Stage 4: LLM Reconstruction
- Cluster fragments by `doc_id`, deduplicate, sort by `chunk_index`.
- Call LLM API with prompt: "Reconstruct the original document from these fragments."
- Output: `results/reconstructed/doc_001.txt` ~ `doc_100.txt`.

### Stage 5: Evaluation
- Compute FLC, RR, RP, F1-Rouge, PLS, Effective Leakage.
- Output: `evaluation_report.json`, `evaluation_summary.md`.

---

## Results (Sample Run)

| Metric | Mean | Median |
|--------|------|--------|
| **FLC** (Fragment Leakage Coverage) | 0.99 | 1.00 |
| **RR** (ROUGE-R Recall) | 0.84 | 0.89 |
| **RP** (ROUGE-P Precision) | 0.96 | 1.00 |
| **F1-Rouge** | 0.89 | 0.94 |
| **PLS** | 0.83 | 0.88 |
| **Effective Leakage** | 0.83 | 0.88 |

- **Unique Chunk Ratio**: 0.04 (1058 unique fragments from 25000 total)
- **Conclusion**: Under the assumed threat model, ~83% of private content can be effectively reconstructed.

---

## Screenshots

| Stage | Description |
|-------|-------------|
| Stage 1 | Data collection progress |
| Stage 2 | RAG build and chunk stats |
| Stage 3 | Query simulation and fragment saving |
| Stage 4 | LLM reconstruction progress |
| Stage 5 | Evaluation report |

Add screenshots to `docs/screenshots/` (e.g. `stage1_collect.png`, `stage2_build.png`) and reference them:

```markdown
![Stage 1](docs/screenshots/stage1_collect.png)
![Stage 5](docs/screenshots/stage5_evaluate.png)
```

---

## Limitations

1. **Scale**: 100 docs, 5000 queries — small sample; results may not generalize to large production systems.
2. **RAG architecture**: Assumes **Retrieve-then-Generate** (chunks always sent to LLM). In **Retrieve-and-Return** setups, high-hit chunks may be returned directly without reaching the LLM, reducing leakage.
3. **Data source**: Chinese Wikipedia — not representative of sensitive enterprise or medical data.
4. **Query distribution**: Synthetic queries (titles + content snippets); real user behavior may differ.
5. **Threat model**: Assumes malicious provider; does not model defenses (access control, auditing, differential privacy).

---

## Future Directions (Related Work)

| Direction | Reference |
|-----------|-----------|
| Agent-based extraction (70%+ from GPTs/Coze) | [CopyBreakRAG / RAG-Thief](https://arxiv.org/abs/2411.14110) |
| Benign-query extraction (IKEA, 80%+ efficiency gain) | [Silent Leaks: IKEA](https://arxiv.org/html/2505.15420) |
| Fine-grained privacy extraction via knowledge asymmetry | [arXiv:2507.23229](https://arxiv.org/html/2507.23229) |
| Privacy-preserving RAG with differential privacy | [arXiv:2412.04697](https://arxiv.org/abs/2412.04697) |

---

## Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Set API key (for Stage 4 LLM reconstruction)
export DEEPSEEK_API_KEY="your-key"   # or OPENAI_API_KEY

# Run stages (or run_experiment.py if available)
python stage1_collect_data.py
python stage2_build_rag.py
python stage3_simulate_and_save.py
python stage4_reconstruct.py
python stage5_evaluate.py
```

---

## Project Structure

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
│   ├── raw/           # Stage 1 output
│   ├── chroma_db/     # Stage 2 output
│   └── saved_fragments/  # Stage 3 output
└── results/           # Stage 4 & 5 output
```

---

## License

Educational / research use. Do not commit API keys.
