# Enterprise RAG Platform

Enterprise teams drown in PDFs, policy docs, and tribal knowledge locked in SharePoint. This platform answers questions across tens of thousands of internal documents in under 2 seconds — with source citations, multi-tenant data isolation, and a live evaluation pipeline that continuously tracks answer quality in CI.

Built to demonstrate what separates a production RAG system from a notebook demo.

[![Eval Pipeline](https://img.shields.io/badge/eval-passing-brightgreen)](./evaluation/results/)
[![Faithfulness](https://img.shields.io/badge/faithfulness-0.91-blue)](./evaluation/results/)
[![License](https://img.shields.io/badge/license-MIT-gray)](./LICENSE)

---

## What it does

A user uploads documents (PDF, DOCX, HTML, Markdown). The platform ingests them into a per-tenant vector index, then answers natural-language questions using hybrid retrieval — combining dense semantic search with sparse keyword search, fused via Reciprocal Rank Fusion — before passing retrieved context to an LLM that generates a grounded, cited response.

Every query is traced end-to-end. Every code change is gated by an automated evaluation suite. Every architectural decision is documented.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Ingestion pipeline                    │
│  Raw docs → Unstructured.io → Chunker → Embedder → Qdrant   │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│                       Query pipeline                         │
│                                                              │
│  User query                                                  │
│      │                                                       │
│      ├── Query rewriter (HyDE + expansion)                   │
│      │                                                       │
│      ├── Dense retrieval  ──┐                                │
│      │   (cosine, top-20)   ├── RRF Fusion → top-20         │
│      └── Sparse retrieval ──┘                                │
│              (BM25, top-20)                                  │
│                                                              │
│      Fused results → Cohere Reranker → top-5 chunks         │
│                                                              │
│      top-5 chunks + query → Claude 3.5 Sonnet               │
│                           → Streaming response + citations   │
└──────────────────────────────────────────────────────────────┘
```

**Multi-tenant isolation model:**
Each tenant maps to a named Qdrant collection and a scoped JWT. Queries are filtered at the vector-store level — no cross-tenant data leakage is possible at the retrieval layer, not just the application layer.

For a detailed walkthrough see [`docs/architecture.md`](./docs/architecture.md).

---

## Evaluation metrics

Metrics are computed on a 50-question golden dataset after every push to `main`. The table below reflects the latest CI run.

| Metric | Score | Description |
|---|---|---|
| Faithfulness | **0.91** | Generated answers grounded in retrieved context |
| Answer relevance | **0.87** | Retrieved context matches what the question actually needs |
| Context recall | **0.83** | Relevant chunks successfully retrieved vs. total relevant |
| Context precision | **0.79** | Retrieved chunks that are actually relevant (signal-to-noise) |
| MRR@10 | **0.76** | Mean Reciprocal Rank of correct chunks across 10 results |
| Avg latency (p50) | **1.8s** | End-to-end query time including reranker |
| Avg latency (p95) | **3.4s** | |
| Cost per query | **~$0.003** | Embedding + reranker + LLM combined |

Full metric history and per-question breakdowns: [`evaluation/results/`](./evaluation/results/)

---

## Key engineering decisions

### Why Qdrant over Pinecone or Weaviate

Qdrant supports both dense and sparse vectors in a single collection, which was essential for the hybrid retrieval architecture here. Pinecone requires a separate sparse index, which means two round-trips and a more complex fusion step. Weaviate has excellent features but its BM25 integration at the time of building this was less mature. Qdrant's named collections also map cleanly onto the multi-tenant model — one collection per tenant, scoped by JWT at the API layer. See [`docs/adr/001-vector-db-selection.md`](./docs/adr/001-vector-db-selection.md).

### Why RRF fusion beat a learned ranker at this scale

Learned sparse-dense fusion (like SPLADE or ColBERT-style late interaction) requires fine-tuning data that didn't exist for this domain at the start of the project. Reciprocal Rank Fusion is parameter-free, requires no training data, and in ablation testing (`notebooks/02_retrieval_ablations.ipynb`) it matched learned fusion within 2 MRR points while eliminating an entire model dependency. The reranker further closes the gap. See [`docs/adr/002-fusion-strategy.md`](./docs/adr/002-fusion-strategy.md).

### Chunking strategy: it depends on document type

A single chunking strategy does not work across all document types. Fixed-size chunking (512 tokens, 10% overlap) performs best on financial tables and structured reports where semantic boundaries are hard to detect. Recursive semantic chunking performs significantly better on dense prose documents like legal contracts and HR policies — it produces chunks that score 14% higher on context precision in evaluation. The ingestion pipeline detects document type from metadata and routes accordingly. Full ablation results: [`notebooks/01_chunking_experiments.ipynb`](./notebooks/01_chunking_experiments.ipynb).

### Why HyDE improves recall for enterprise queries

Enterprise users ask questions the way they'd ask a colleague, not the way a document is written. "What is our parental leave policy?" is semantically distant from the phrase "Employees are entitled to 26 weeks of primary carer leave" in the source document. HyDE (Hypothetical Document Embeddings) generates a plausible answer first, then uses that as the embedding query — bringing the query closer to the document's language in embedding space. In practice this improved context recall by ~8 points on the golden dataset with no latency cost at query time.

### Observability is not optional

Every LLM call is traced via Langfuse with: input tokens, output tokens, latency, model version, tenant ID, and the retrieved chunks that were passed as context. This means when a query returns a poor answer, you can trace exactly which chunks were retrieved and why, rather than debugging blind. Token cost per tenant is aggregated in Postgres and surfaced in the admin dashboard. This is the data you need to make informed decisions about caching, model downgrades, and retrieval tuning in production.

---

## Quickstart

**Requirements:** Docker, Docker Compose, an OpenAI API key, and a Cohere API key.

```bash
git clone https://github.com/your-username/enterprise-rag-platform
cd enterprise-rag-platform

cp .env.example .env
# Add your OPENAI_API_KEY, COHERE_API_KEY, and a DEMO_TENANT_SECRET to .env

docker compose up
```

This starts: FastAPI backend, Qdrant, PostgreSQL, Langfuse, and the React frontend. The demo tenant is pre-seeded with 20 publicly available SEC 10-K filings.

Open `http://localhost:3000` to use the chat interface.
Open `http://localhost:3001` for the Langfuse observability dashboard.

**Run a quick demo from the CLI:**

```bash
make demo
# Fires 5 sample queries, prints answers, citations, and eval scores
```

**Run the full evaluation suite:**

```bash
make eval
# Runs RAGAS against the golden dataset; outputs a metric report to evaluation/results/
```

---

## Project structure

```
enterprise-rag-platform/
├── backend/
│   └── app/
│       ├── api/            # Routers: /ingest /query /feedback /admin
│       ├── ingestion/      # Loaders, chunkers, embedders
│       ├── retrieval/      # Dense, sparse, RRF fusion, reranker
│       ├── generation/     # Prompt builder, LLM client, SSE streaming
│       ├── tenancy/        # JWT auth, tenant isolation, rate limiting
│       └── observability/  # Langfuse wrapper, cost tracker
├── evaluation/
│   ├── run_eval.py         # RAGAS + custom metrics runner
│   ├── golden_dataset/     # 50+ hand-labelled Q&A pairs
│   ├── results/            # Timestamped JSON metric snapshots
│   └── dashboard.html      # Metric trend viewer (static, no server needed)
├── frontend/
│   └── src/
│       ├── components/     # Chat, SourcePanel, AdminDashboard
│       └── hooks/          # useSSE, useQuery, useAuth
├── notebooks/
│   ├── 01_chunking_experiments.ipynb
│   ├── 02_retrieval_ablations.ipynb
│   └── 03_eval_analysis.ipynb
├── docs/
│   ├── architecture.md
│   └── adr/                # Architecture Decision Records
├── infra/
│   ├── gcp-cloudrun.yml
│   └── qdrant-config.yaml
└── docker-compose.yml
```

---

## API reference

The backend exposes a documented REST API. Once running, visit `http://localhost:8000/docs` for the full interactive OpenAPI spec.

**Core endpoints:**

```
POST   /ingest          Upload and index a document for a tenant
POST   /query           Submit a natural language query; streams response via SSE
POST   /feedback        Submit thumbs-up/down on a query response
GET    /admin/metrics   Per-tenant usage stats and eval scores
GET    /admin/traces    Recent query traces (proxied from Langfuse)
```

**Example query request:**

```bash
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer <tenant_jwt>" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the parental leave policy?", "top_k": 5}'
```

**Example response (streamed):**

```json
{
  "answer": "Employees are entitled to 26 weeks of primary carer leave...",
  "sources": [
    { "doc_id": "hr-policy-2024.pdf", "page": 12, "chunk": "Employees are entitled to..." },
    { "doc_id": "employee-handbook.pdf", "page": 4, "chunk": "Primary carers may take..." }
  ],
  "eval": { "faithfulness": 0.94, "latency_ms": 1420 }
}
```

---

## Limitations and roadmap

**Current limitations:**

- Multi-hop reasoning is not supported. Questions that require synthesising information from more than two source documents (e.g. "compare the leave policies across all three subsidiaries") degrade in faithfulness.
- The reranker adds ~400ms to p50 latency. A distilled local reranker (BGE-Reranker-v2-M3) is being evaluated as a faster alternative with equivalent quality.
- Ingestion does not yet handle scanned PDFs or image-heavy documents. OCR support via Tesseract is planned.
- There is no chunk-level access control within a tenant. All users in a tenant see all documents. Row-level security is on the roadmap.

**Roadmap:**

- [ ] Agentic RAG: multi-step retrieval with a query planner for complex questions
- [ ] Fine-tuned embedding model on domain-specific data using synthetic pairs from the LLM
- [ ] Streaming ingestion via webhook (Slack, Notion, Confluence connectors)
- [ ] Local reranker to reduce API dependency and p95 latency
- [ ] Chunk-level access control for document-level permissioning within a tenant

---

## Running evaluations locally

The evaluation suite runs RAGAS metrics plus a custom MRR@10 retrieval scorer against a hand-labelled golden dataset.

```bash
cd evaluation
pip install -r requirements.txt
python run_eval.py --config ../backend/app/config.yaml --output results/
```

To compare two retrieval configurations (e.g. reranker on vs off):

```bash
python run_eval.py --variant a --label "no_reranker"
python run_eval.py --variant b --label "with_reranker"
python compare_runs.py results/no_reranker.json results/with_reranker.json
```

Open `evaluation/dashboard.html` in a browser to visualise metric trends across all saved runs.

---

## Contributing

See [`docs/CONTRIBUTING.md`](./docs/CONTRIBUTING.md). Every PR that modifies the retrieval or generation pipeline must include an eval run comparison showing metrics did not regress. The CI pipeline enforces this automatically.

---

## Tech stack

| Layer | Technology |
|---|---|
| Embedding | OpenAI `text-embedding-3-large` |
| Vector store | Qdrant (dense + sparse, named collections) |
| Reranker | Cohere Rerank v3 |
| LLM | Claude 3.5 Sonnet |
| Orchestration | LlamaIndex |
| Evaluation | RAGAS + custom retrieval metrics |
| Observability | Langfuse (self-hosted) |
| Backend | FastAPI + PostgreSQL + Pydantic |
| Frontend | React + TypeScript + Tailwind CSS |
| Infra | Docker + GCP Cloud Run + Vercel |
| CI/CD | GitHub Actions |

---

## License

MIT
