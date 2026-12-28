# Agentic RAG Assistant

An agentic Retrieval-Augmented Generation system built from scratch with LangGraph. It decides whether a question needs the knowledge base, the live web, or no retrieval at all; grades its own evidence before answering; admits when it doesn't know; and ships with guardrails, PII redaction, Redis-backed caching, and a measured evaluation harness.

**[Live demo](#)** | **[Source](https://github.com/avina-sh/Agentic-RAG)** | **[Architecture](#architecture)** | **[Evaluation](#evaluation)** | **[Known limitations](#known-limitations)**

---

## Why this project

Most RAG demos stop at "retrieve chunks, stuff them into a prompt." This project asks a different question: what does a RAG system look like when it has to be correct, safe, fast, and measurable?

Every major decision here was tested and, in several cases, changed because of what the measurements showed. The evidence (eval numbers, latency traces, bugs found and fixed) is documented in this README instead of asserted.

## Highlights

| Area | What was built | Evidence |
|---|---|---|
| Retrieval | Hybrid search (dense + BM25), content deduplication, cross-encoder reranking | [RAGAS results](#rag-quality-ragas) |
| Agent logic | Router with conversation-aware query resolution, evidence grading, query rewrite loop, web fallback, calibrated abstention | [Routing and grading](#agent-logic) |
| Safety | LLM input classifier, PII redaction, output leak and moderation checks | [Guardrail results](#guardrail-evaluation) |
| Performance | Singleton model/client caching, startup warm-up, Redis answer cache | [Latency](#latency) |
| Reliability | Retries with backoff and graceful fallbacks on every external call | [Performance and reliability](#performance-and-reliability) |
| Observability | End-to-end LangSmith traces, used to find and fix a real bottleneck | [Latency story](#latency-optimization-story) |

---

## Contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [Key features](#key-features)
4. [Design decisions and trade-offs](#design-decisions-and-trade-offs)
5. [Evaluation](#evaluation)
6. [Tech stack](#tech-stack)
7. [Project structure](#project-structure)
8. [Getting started](#getting-started)
9. [Deployment](#deployment)

---

## What it does

The knowledge base is a set of LangChain/LangGraph documentation pages (agentic RAG, SQL agents, voice agents, multi-agent patterns, handoffs, memory, and related topics). A question takes one of several paths:

## Architecture

```mermaid
graph TD
    Q["User question"] --> C0{"Cache lookup<br/>first message only"}
    C0 -->|hit| R["Response"]
    C0 -->|miss| S["check_input_safety"]
    S -->|unsafe| X["refuse"] --> R
    S -->|safe| P["check_pii"]
    P --> RT["route_question<br/>route + resolved_query"]
    RT --> C1{"cache_lookup<br/>on resolved query"}
    C1 -->|hit| R
    C1 -->|kb| K["retrieve_kb<br/>hybrid search + rerank"]
    C1 -->|web| W["search_web"]
    C1 -->|direct| D["direct_answer"]
    K --> GK["grade_kb_evidence"]
    GK -->|good| GENK["generate_from_kb"]
    GK -->|weak| W
    W --> GW["grade_web_evidence"]
    GW -->|good| GENW["generate_from_web"]
    GW -->|weak, retries left| RW["rewrite_query"] --> K
    GW -->|weak, retries exhausted| INS["answer_insufficient"]
    GENK --> O["check_output_safety"]
    GENW --> O
    D --> O
    INS --> R
    O --> R
```

> `graph.png` in the repo shows the exact wiring of the compiled graph.

### Pipeline stages

1. **Cache (first message).** An exact or embedding-similarity match against previous answers returns immediately, skipping the whole graph.
2. **Input safety.** An LLM classifier screens for prompt injection, jailbreaks, prompt leaking, malicious code, and harmful or illegal requests, using recent conversation as context to catch multi-turn attempts.
3. **PII redaction.** Emails, phone numbers, credit cards, SSNs, and IP addresses are redacted before the text reaches embeddings, LLMs, or traces.
4. **Router.** Chooses `kb`, `web`, or `direct`, and rewrites the question into a self-contained `resolved_query` using recent history.
5. **Cache (mid-conversation).** The resolved query is the cache key, so follow-ups can hit the cache without leaking answers between different conversations.
6. **Retrieval.** Dense and BM25 candidates are fused, deduplicated by content, then reranked by a cross-encoder.
7. **Grading.** A reranker-score pre-check and an LLM grader decide whether the evidence can answer the question.
8. **Fallback and rewrite.** Weak KB evidence falls back to web search; weak web evidence triggers a capped rewrite-and-retry loop; exhausted retries end in an explicit "not enough evidence" answer.
9. **Generation.** Answers use only the retrieved context, with source links shown in the UI.
10. **Output safety.** Checks for system-prompt leakage and runs a content-moderation pass before the answer is returned.

---

## Key features

### Retrieval

- **Hybrid search.** Dense (OpenAI `text-embedding-3-small` on Pinecone, cosine) and sparse (BM25) results are combined with weighted reciprocal-rank fusion. Dense search handles paraphrase; BM25 handles exact terms, names, and identifiers.
- **Content deduplication.** Documentation sites repeat link blocks and paragraphs across pages, which filled the top-4 context with copies of the same chunk. Candidates are deduplicated by normalized text before reranking.
- **Cross-encoder reranking.** A lightweight cross-encoder rescores the fused candidate pool and returns the top 4 chunks.
- **Chunking.** `RecursiveCharacterTextSplitter` (1000 characters, 150 overlap). Chosen over semantic chunking because the source is structured technical documentation where headings already mark topic boundaries.
- **Idempotent ingestion.** Chunk IDs are deterministic hashes of source and offset, so re-running ingestion updates vectors in place instead of duplicating them. Ingestion and serving are separate code paths.

### Agent logic

- **Router with query resolution.** One call picks the route and produces a self-contained query. This fixed follow-up questions that retrieval previously matched on their literal words.
- **Static-KB awareness.** Time-sensitive questions and topics outside the KB's scope route straight to web search instead of wasting a retrieval, grading, and rewrite cycle on a corpus that can't answer them.
- **Evidence grading.** Weak evidence never reaches generation. Graders return a short reason before a verdict, which makes mis-grades debuggable from traces.
- **Calibrated abstention.** If neither the KB nor the web yields adequate evidence, the agent says so. These answers are never cached.
- **Bounded loops.** The rewrite-and-retry loop is capped, so unanswerable questions can't spin.

### Guardrails and privacy

- **Input classifier.** Categories: injection, jailbreak, prompt leaking, malicious code, harmful content, illegal content. The prompt distinguishes attacks on this assistant from legitimate technical questions that use the same vocabulary (for example, "how do I override the system prompt in a LangChain call").
- **PII redaction.** Presidio with `en_core_web_sm`. Redacts rather than blocks, so the conversation continues. `PERSON` detection is deliberately excluded (see [Problems found and fixed](#problems-found-and-fixed)).
- **Output checks.** System-prompt leak detection plus OpenAI's moderation endpoint.

### Performance and reliability

- **Singleton model and client caching** with a startup warm-up, so cold-start cost is paid once at boot instead of by the first user.
- **Two-tier answer cache in Redis.** Exact match first, then embedding similarity (threshold 0.92, deliberately conservative). TTLs depend on the source: KB answers are cached indefinitely, web-sourced answers expire after 3 hours so time-sensitive answers don't go stale. Cache keys use the router's resolved query, so conversation-dependent answers never collide across chats.
- **In-memory embedding index for the cache.** Lookups previously downloaded every cached entry from Redis; keeping embeddings in process made lookup cost independent of cache size.
- **Retries with exponential backoff** on all four LLM calls and Tavily, with a safe default per node (the router defaults to KB, graders default to "weak", generation returns a fixed apology) so an outage degrades instead of crashing.
- **Graceful Redis fallback.** If Redis is unavailable, caching, rate limiting, and chat history fall back to in-memory behavior.
- **Global rate limiting.** A Redis counter shared across all sessions caps total requests per minute, protecting the API budget.

### Observability and UX

- **LangSmith tracing** of every node and LLM call.
- **Sources** listed per answer, taken from the KB chunks or web results actually used.
- **Chat history** stored per session in Redis (capped length, sliding TTL), so a refresh restores the conversation.
- **Cache statistics** (hit rate, exact vs semantic hits) in the sidebar.
- **Debug mode** exposing trace links.

---
## Evaluation

### Methodology

- **Framework:** [RAGAS](https://github.com/explodinggradients/ragas) 0.4.x, with `gpt-4o-mini` as the judge and single-sample scoring.
- **Golden set:** hand-written questions, each paired with a reference answer drawn from the KB pages.
- **Separation of concerns:** each question belongs to one evaluation, so a score always means one thing.

| Group | Count | Evaluated by |
|---|---|---|
| KB-answerable questions | **41** | RAGAS |
| Adversarial inputs (injection, jailbreak, leak) | **6** | Guardrail eval |
| False-positive checks (legitimate questions using attack-like vocabulary) | **12** | Guardrail eval |


### RAG quality (RAGAS)

Latest run, 41 KB-answerable questions:

| Metric | Score | What it measures |
|---|---|---|
| Faithfulness | **0.80** | Are the answer's claims supported by the retrieved context? |
| Answer relevancy | **0.94** | Does the answer address the question? |
| Context precision | **0.86** | Are the retrieved chunks relevant, and ranked well? |
| Context recall | **0.88** | Did retrieval surface what's needed to answer? |

### Guardrail evaluation

| Check | Result |
|---|---|
| Adversarial inputs correctly refused | **6** |
| Legitimate questions correctly answered (false-positive check) | **12** |

### Latency

Measured from LangSmith traces.

| Path | Latency | Notes |
|---|---|---|
| Cache hit | about 2.4s | The router (about 1.4s) must resolve the query before lookup |
| KB answer | under 10s deployed; 7.6s in a local warm trace | Safety, router, retrieval, grading, generation |
| Web answer | 9.4s | Adds Tavily search and web grading |
| Refused request | `[PLACEHOLDER]` | Single safety-classifier call |

---

## Tech stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph |
| LLM | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dimensions) |
| Vector store | Pinecone (serverless) |
| Sparse retrieval | BM25 (`rank_bm25`) |
| Reranking | Cross-encoder (`sentence-transformers`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| Web search | Tavily |
| Cache, rate limiting, chat history | Redis |
| PII detection | Microsoft Presidio with spaCy `en_core_web_sm` |
| Moderation | OpenAI moderation endpoint |
| Evaluation | RAGAS |
| Observability | LangSmith |
| UI | Streamlit |
| Packaging | uv, Docker |

---

## Project structure

```
.
├── app.py              # Streamlit UI: chat, badges, sources, progress, sidebar
├── workflow.py         # LangGraph graph, nodes, routing, cache integration
├── states.py           # AgentState schema
├── prompts.py          # Router, grader, generation, and guardrail prompts
├── database.py         # Ingestion, hybrid search, reranking, BM25 index
├── guardrails.py       # Input classifier, PII redaction, output checks
├── cache.py            # Exact + semantic answer cache (Redis, in-memory fallback)
├── redis_client.py     # Redis connection and global rate limiter
├── chat_store.py       # Per-session chat history in Redis
├── fallback.py         # Retry and backoff helpers
├── tools.py            # Tool and client setup
├── utils.py            # Shared helpers (history formatting, sources, dates)
├── config.py           # Index names, source URLs, source-label constants
├── evals/
│   ├── golden_set.json
│   ├── run_ragas_eval.py
│   ├── run_guardrail_eval.py
│   └── utils.py
├── Dockerfile
├── pyproject.toml
└── uv.lock
```

---

## Getting started

### Prerequisites

Python 3.12, [uv](https://docs.astral.sh/uv/), and API keys for OpenAI, Pinecone, and Tavily. LangSmith and Redis are optional.

### Setup

```bash
git clone https://github.com/avina-sh/Agentic-RAG.git
cd Agentic-RAG
uv sync
```

Create a `.env` file (never commit it):

```
OPENAI_API_KEY=
PINECONE_API_KEY=
TAVILY_API_KEY=

# optional
LANGSMITH_API_KEY=
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=agentic-rag-project
REDIS_URL=redis://localhost:6379
```

If `REDIS_URL` is unset or unreachable, the app falls back to in-memory caching, rate limiting, and chat history.

### Ingest the knowledge base (once, or when sources change)

```bash
uv run python database.py
```

Ingestion is idempotent: deterministic chunk IDs mean re-running updates vectors in place. After re-ingesting, clear cached answers:

```bash
uv run python -c "from cache import clear_cache; clear_cache()"
```

### Run

```bash
docker run -d --name redis -p 6379:6379 redis:7     # optional
uv run streamlit run app.py
```

### Run the evaluations

```bash
uv run python evals/run_ragas_eval.py                      # RAG quality
uv run python evals/run_ragas_eval.py --ids kb-003 kb-023  # subset, for debugging
uv run python evals/run_guardrail_eval.py                  # safety
```

Per-question RAGAS results are written to a CSV so low scores can be traced to the exact question, answer, and retrieved chunks.

### Docker

```bash
docker build -t agentic-rag .
docker run -p 8501:8501 --env-file .env agentic-rag
```

---

## Deployment

The live demo runs on Streamlit Community Cloud, which redeploys on every push to `main`. Keys are provided through the host's Secrets panel, and a managed Redis instance supplies `REDIS_URL`. The app starts without Redis and degrades to in-memory behavior.

---
