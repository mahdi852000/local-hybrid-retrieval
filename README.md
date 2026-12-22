
# Local Hybrid Retrieval System

A modular, locally executed document retrieval system combining lexical
search, multilingual semantic retrieval, reciprocal rank fusion, and
cross-encoder reranking.

The project focuses on comparing retrieval strategies through quantitative
evaluation, reproducible experiments, and source-level traceability.

## Overview

Traditional keyword-based retrieval is efficient but may struggle with
semantic similarity and multilingual queries. Dense retrieval addresses
some of these limitations by representing documents and queries as
embedding vectors.

This project implements four retrieval approaches within a unified
pipeline and evaluates their effectiveness and computational cost
under different query categories.

## Key Features

- Recursive PDF and TXT document ingestion
- Text extraction and normalization
- Configurable overlapping text chunks
- Deterministic document and chunk identifiers
- BM25 lexical retrieval
- Multilingual semantic retrieval using Sentence Transformers
- FAISS-based vector similarity search
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Multilingual cross-encoder reranking
- Unified command-line search interface
- Document and page-level source traceability
- Quantitative retrieval evaluation
- JSON and CSV benchmark reports
- 88 automated tests
- CPU-based local inference

## System Architecture

```mermaid
flowchart TD
    A[PDF and TXT Documents] --> B[Document Loader]
    B --> C[Text Extractor]
    C --> D[Text Cleaning and Chunking]

    D --> E[BM25 Index]
    D --> F[Embedding Service]
    F --> G[FAISS Vector Index]

    Q[User Query] --> H[BM25 Retriever]
    Q --> I[Semantic Retriever]

    E --> H
    G --> I

    H --> J[Reciprocal Rank Fusion]
    I --> J

    J --> K[Cross-Encoder Reranker]

    H --> L[Retrieval Results]
    I --> L
    J --> L
    K --> L

    L --> M[CLI and Source Metadata]
    L --> N[Evaluation Framework]
    N --> O[JSON and CSV Reports]
```

The architecture separates document processing, retrieval, reranking,
and evaluation into independent components. The retrieval pipeline
provides a unified interface for selecting and comparing search methods.

## Retrieval Methods

### BM25

Sparse lexical retrieval based on term frequency, inverse document
frequency, and document length normalization.

Implemented using `rank-bm25`.

### Semantic Retrieval

Dense retrieval using multilingual sentence embeddings.

Embedding model:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

- Embedding dimension: 384
- L2-normalized embeddings
- FAISS IndexFlatIP
- Inner product equivalent to cosine similarity for normalized vectors

### Hybrid Retrieval

Combines lexical and semantic rankings using Reciprocal Rank Fusion.

The RRF score of a document is calculated as:

$$
RRF(d) = \sum_{r \in R_d} \frac{1}{k + rank_r(d)}
$$

where:

- `d` is a retrieved chunk.
- `R_d` is the set of rankings containing that chunk.
- `rank_r(d)` is its position in ranking `r`.
- `k` is a smoothing constant, set to 60 by default.

Rank-based fusion avoids directly combining incompatible BM25
and semantic similarity scores.

### Cross-Encoder Reranking

Hybrid retrieval candidates are reranked using a multilingual
cross-encoder that jointly processes the query and candidate text.

Model:

`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`

The reranker assigns relevance scores to query-chunk pairs and
produces a revised ranking.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | CPU-based model inference |
| Sentence Transformers | Embeddings and cross-encoder reranking |
| FAISS | Dense vector indexing and similarity search |
| rank-bm25 | Lexical retrieval |
| PyMuPDF | PDF text extraction |
| NumPy | Numerical operations |
| pytest | Automated testing |
| uv | Dependency and environment management |

## Project Structure

```text
local-hybrid-retrieval/
├── data/
│   ├── documents/
│   │   └── sample.txt
│   └── benchmarks/
│       ├── corpus.json
│       ├── queries.json
│       └── results/
├── src/
│   ├── ingestion/
│   │   ├── document_loader.py
│   │   └── text_extractor.py
│   ├── preprocessing/
│   │   ├── text_cleaner.py
│   │   ├── text_chunker.py
│   │   └── tokenizer.py
│   ├── retrieval/
│   │   ├── bm25_retriever.py
│   │   ├── embedding_service.py
│   │   ├── semantic_retriever.py
│   │   ├── reciprocal_rank_fusion.py
│   │   ├── hybrid_retriever.py
│   │   └── retrieval_pipeline.py
│   ├── reranking/
│   │   └── cross_encoder_reranker.py
│   ├── evaluation/
│   │   ├── benchmark_loader.py
│   │   ├── metrics.py
│   │   ├── evaluator.py
│   │   └── run_benchmark.py
│   ├── models/
│   └── main.py
├── tests/
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

### Requirements

- Python 3.12 or later
- uv package manager
- Internet access for the initial dependency and model downloads

The project was developed and tested using Python 3.12
on Ubuntu under WSL2.

### Environment Setup

From the repository root:

```bash
uv sync --locked
```

The repository includes a lock file to support reproducible
dependency installation.

Pretrained models are downloaded on their first use and cached locally.
Subsequent inference runs locally without requiring a hosted inference API.

## Usage

Place PDF or TXT documents inside `data/documents/`
or specify a different document directory.

### Hybrid Search

```bash
uv run python -m src.main \
    --documents data/documents \
    --query "What is OPC UA?" \
    --mode hybrid \
    --top-k 5
```

### Semantic Search

```bash
uv run python -m src.main \
    --query "Industrial communication protocols" \
    --mode semantic
```

### Lexical Search

```bash
uv run python -m src.main \
    --query "OPC UA" \
    --mode bm25
```

### Cross-Encoder Reranking

```bash
uv run python -m src.main \
    --query "Industrial interoperability" \
    --mode reranked \
    --top-k 3
```

### Multilingual Search

```bash
uv run python -m src.main \
    --query "Industrielle Kommunikation" \
    --mode semantic
```

### Command-Line Options

| Argument | Default | Description |
|---|---|---|
| `--documents` | `data/documents` | Document directory |
| `--query` | Required | Search query |
| `--mode` | `hybrid` | Retrieval method |
| `--top-k` | `5` | Maximum number of results |
| `--chunk-size` | `150` | Maximum words per chunk |
| `--overlap` | `30` | Overlapping words between chunks |

To display all available options:

```bash
uv run python -m src.main --help
```

## Source Traceability

Each retrieval result includes:

- Rank
- Retrieval score
- Retrieval method
- Source document name
- Source document path
- Page number, when applicable
- Deterministic chunk identifier
- Retrieved text

Example output:

```text
Rank: 1
Score: 0.0328
Method: hybrid
Source: sample.txt
Path: data/documents/sample.txt
Page: N/A
Chunk ID: 7e9aed5b-df0e-515e-a505-5af8b1d28a9e

OPC UA enables industrial interoperability.
```

Retrieval scores are method-specific and should not be directly
compared across different retrieval approaches.

## Evaluation Framework

The evaluation framework compares retrieval effectiveness and
query-processing latency using predefined relevance judgments.

### Benchmark Dataset

The benchmark contains a manually constructed synthetic corpus
and bilingual English-German queries.

| Property | Value |
|---|---:|
| Corpus chunks | 20 |
| Benchmark queries | 15 |
| Retrieval methods | 4 |
| Query categories | 5 |
| Evaluated K values | 1, 3, 5 |
| Total measured evaluations | 180 |

The benchmark covers five query categories:

- Lexical retrieval
- Semantic retrieval
- Cross-lingual retrieval
- Disambiguation
- Hybrid retrieval

Relevance judgments use a graded scale from 0 to 3.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Precision@K | Proportion of relevant results relative to K |
| Recall@K | Proportion of relevant chunks successfully retrieved |
| MRR@K | Mean reciprocal rank of the first relevant result within K |
| nDCG@K | Ranking quality based on graded relevance |
| Mean latency | Average query-processing time in milliseconds |

The evaluation excludes model loading and index construction from
query latency measurements. A warm-up query is executed for each
retrieval method before the measured evaluations.

### Running the Benchmark

```bash
uv run python -m src.evaluation.run_benchmark
```

Generated reports are stored in:

```text
data/benchmarks/results/
├── metadata.json
├── detailed_results.json
├── overall_results.json
├── overall_results.csv
├── category_results.json
└── category_results.csv
```

## Experimental Results

The following results were obtained using CPU-based inference
on the synthetic benchmark dataset.

### Overall Retrieval Performance

Results at K=5:

| Method | Precision@5 | Recall@5 | MRR@5 | nDCG@5 | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.1733 | 0.5444 | 0.6667 | 0.5837 | **0.11** |
| Semantic | **0.3333** | **0.9833** | **1.0000** | **0.9549** | 11.64 |
| Hybrid | **0.3333** | **0.9833** | 0.9667 | 0.9113 | 11.98 |
| Reranked | 0.2667 | 0.8722 | 0.9667 | 0.8820 | 109.63 |

### Ranking Quality Across Retrieval Depths

| Method | nDCG@1 | nDCG@3 | nDCG@5 |
|---|---:|---:|---:|
| BM25 | 0.5714 | 0.5854 | 0.5837 |
| Semantic | **0.9048** | **0.9413** | **0.9549** |
| Hybrid | 0.8000 | 0.8732 | 0.9113 |
| Reranked | 0.8381 | 0.8791 | 0.8820 |

### Category-Level Evaluation

nDCG@5 by query category:

| Category | BM25 | Semantic | Hybrid | Reranked |
|---|---:|---:|---:|---:|
| Lexical | 0.982 | **1.000** | **1.000** | 0.982 |
| Semantic | 0.250 | **1.000** | 0.908 | 0.908 |
| Cross-lingual | 0.330 | **0.918** | 0.845 | 0.891 |
| Disambiguation | **1.000** | **1.000** | **1.000** | **1.000** |
| Hybrid | 0.745 | 0.826 | **0.829** | 0.544 |

### System Performance

| Measurement | Result |
|---|---:|
| Model loading | 3.99 s |
| Index construction | 82.26 ms |
| Total measured evaluations | 180 |

### Observations

- BM25 achieved the lowest query-processing latency but showed
  limitations on semantic and cross-lingual queries.
- Semantic retrieval achieved the highest overall ranking quality
  across all evaluated K values.
- Hybrid retrieval matched semantic retrieval in Recall@5 and
  achieved a marginally higher nDCG@5 in the hybrid query category.
- Cross-encoder reranking improved hybrid nDCG at K=1 and K=3,
  but did not consistently improve retrieval quality across all
  categories and retrieval depths.
- Reranking introduced a substantially higher computational cost.

These observations illustrate the importance of evaluating retrieval
quality and computational cost together rather than assuming that
additional architectural complexity always improves performance.

## Automated Testing

The project includes 88 automated tests covering:

- Document loading and text extraction
- Text chunking and overlap validation
- BM25 and semantic retrieval
- Reciprocal Rank Fusion
- Hybrid retrieval
- Cross-encoder reranking
- Unified retrieval pipeline
- Evaluation metrics
- Benchmark loading and validation
- Evaluation aggregation
- Command-line interface

Run the complete test suite:

```bash
uv run pytest -q
```

Latest test result:

```text
88 passed in 13.71s
```

## Limitations

- The benchmark uses a small synthetic dataset and is intended
  for exploratory comparison rather than general performance claims.
- The system currently supports text-based retrieval only.
- Scanned PDFs requiring OCR are not supported.
- The default candidate pool size is equal to the benchmark corpus
  size, limiting conclusions about candidate selection at scale.
- Pretrained models are used without domain-specific fine-tuning.
- Latency measurements are hardware-dependent and are based on
  a single measured execution per query, method, and K value.
- Retrieval indexes are constructed in memory for each CLI execution.
- The current CLI initializes both neural models regardless of
  the selected retrieval method.

## Future Work

- Evaluation using larger public retrieval benchmarks
- Retrieval from multimodal documents
- Persistent vector indexes
- Lazy model initialization
- Configurable fusion and reranking strategies
- Repeated latency measurements and statistical analysis
- Integration with locally executed retrieval-augmented generation

## Author

Mahdi Dabiri  