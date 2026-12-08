# 3GPP RAG — Standards Q&A with Hybrid Retrieval

A local Retrieval-Augmented Generation (RAG) system for querying 3GPP technical specifications. It combines **BM25 sparse retrieval** and **ChromaDB vector search**, fused with **Reciprocal Rank Fusion (RRF)**, and answered by a local LLM via [Ollama](https://ollama.com).

## How it works

```
3GPP .docx/.pdf files
        │
        ▼
   ingest.py  ──►  ChromaDB (vector index)
              ──►  BM25 index (pickle)
                        │
                        ▼
   query.py   ──►  Hybrid retrieval (BM25 + vector, RRF fusion)
              ──►  Ollama LLM (llama3.2:3b)
              ──►  Answer
```

## Prerequisites

1. **Python 3.10+**
2. **[Ollama](https://ollama.com)** installed and running locally
3. Pull the required models:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2:3b
   ```

## Setup

```bash
# Clone the repo
git clone https://github.com/waveweaver/3gpp-rag.git
cd 3gpp-rag

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Adding 3GPP Specs

Place your 3GPP specification files (`.docx` or `.pdf`) in `data/specs/`.

Specs can be downloaded from the [3GPP FTP server](https://www.3gpp.org/ftp/Specs/archive/).

Files should follow the standard 3GPP naming convention, e.g.:
```
38331-j20 NR Radio Resource Control (RRC); Protocol specification.docx
```

## Usage

### Step 1 — Ingest specs (run once, or when specs are updated)

```bash
python ingest.py
```

This parses all files in `data/specs/`, chunks the text, embeds each chunk with `nomic-embed-text`, and stores everything in `chroma_db/` and `index/`.

### Step 2 — Query interactively

```bash
python query.py
```

Type a question at the prompt and the system will retrieve the most relevant chunks and generate an answer using the local LLM.

```
Ask a question (or 'exit'): What are the RRC states in NR?
```

## Retrieval benchmark

A clause-level benchmark of the retrievers on five specifications, run on a Kaggle T4 GPU
(`eval/results/run_metadata.json` records model revisions and encode times).

| | |
|---|---|
| Corpus | TS 38.300 (Rel-17 `ib0` and Rel-19 `j40`), TS 38.321 `j40`, TS 38.304 `j30`, TS 23.501 `j90`: 5,675 chunks |
| Questions | 40 hand-written questions, each with gold clause numbers (`eval/questions.jsonl`), plus 8 release-scoped questions whose answer differs between the two TS 38.300 versions |
| Metrics | hit@k (a gold clause in the top k), MRR@10, nDCG@10; for release-scoped questions, the share of top-5 results from the wrong release |
| Statistics | every retriever is paired with BM25 on the same questions; 95% bootstrap interval over questions |

**Plain questions (40):**

| Retriever | hit@1 | hit@5 | MRR@10 | MRR@10 vs BM25 (95% CI) | ms / query |
|---|---:|---:|---:|---|---:|
| BM25 | 0.45 | 0.60 | 0.516 | | 29 |
| all-mpnet-base-v2 | 0.48 | 0.83 | 0.622 | +0.11 (-0.02, +0.24), not established | 25 |
| Qwen3-Embedding-0.6B | 0.55 | 0.88 | 0.672 | +0.16 (+0.01, +0.30) | 68 |
| OTel-Embedding-109M | 0.60 | 0.80 | 0.700 | +0.18 (+0.05, +0.32) | 21 |
| **OTel-Embedding-600M** | **0.65** | 0.85 | **0.735** | **+0.22 (+0.07, +0.37)** | 66 |
| Hybrid BM25 + OTel-600M (RRF) | 0.50 | 0.80 | 0.614 | +0.10 (+0.01, +0.19) | 110 |
| Hybrid + OTel-Reranker-0.6B (top 20) | 0.63 | 0.88 | 0.712 | +0.20 (+0.07, +0.32) | 4,012 |

**Release-scoped questions (8):**

| Retriever | MRR@10 | Wrong release in top 5 |
|---|---:|---:|
| BM25 | 0.348 | 44% |
| BM25 + release filter | 0.708 | 0% |
| Hybrid BM25 + OTel-600M | 0.393 | 42% |
| Hybrid BM25 + OTel-600M + release filter | 0.792 | 0% |

What the numbers show:

* **Dense retrieval beats BM25 on these questions.** Every dense model has a higher MRR@10, and
  for Qwen3 and both OTel models the paired interval excludes zero. The best single retriever
  is OTel-Embedding-600M.
* **Fusing BM25 with a strong dense model lowers its accuracy here.** RRF gives BM25's ranks
  equal weight, and BM25 is the weaker ranker on these paraphrased questions.
* **The reranker recovers most of that loss but costs about 4 s per query on a T4,** so it is
  not worth it on top of the best single model.
* **Without a release filter, about 40% of the top results come from the wrong release.** The
  filter removes them all and roughly doubles MRR@10, so release scoping matters more than
  the choice of embedding model.

Limitations: 40 + 8 questions written for this benchmark, not an independent test set, so the
intervals are wide. The OTel models (AT&T, `att/` on Hugging Face) were trained on telecom
data that includes 3GPP specifications, so their gains on 3GPP text may be inflated by
overlap with their training data. Latencies are from one Kaggle T4 session and are only
comparable within this table.

Reproduce (needs the five .docx files in `data/specs/`; a GPU makes it practical):

```bash
python -m retrieval.run_benchmark --max-seq 512 --out eval/results   # summary.csv, per_question.csv, run_metadata.json
python -m retrieval.paired                                           # paired_vs_bm25.csv
```

## Project Structure

```
3gpp-rag/
├── ingest.py           # Parses specs and builds the hybrid index
├── query.py            # Interactive Q&A interface
├── requirements.txt
├── retrieval/          # Clause-level retrieval benchmark (run_benchmark.py, paired.py)
├── eval/               # Benchmark questions and committed results
├── parsers/
│   ├── docx_parser.py  # DOCX chunker with metadata extraction
│   └── pdf_parser.py   # PDF chunker using LangChain text splitter
├── data/
│   └── specs/          # Place 3GPP .docx/.pdf files here (git-ignored)
├── chroma_db/          # ChromaDB vector store (generated, git-ignored)
└── index/              # BM25 pickle files (generated, git-ignored)
```

## Configuration

Key constants at the top of each script:

| Constant | Default | Description |
|---|---|---|
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `LLM_MODEL` | `llama3.2:3b` | Ollama LLM for answer generation |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `K_EACH` | `6` | Candidates fetched per retriever |
| `FINAL_K` | `5` | Chunks sent to the LLM after RRF fusion |
