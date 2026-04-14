# PT Agent — AI Personal Trainer

An AI coaching agent that works like a real personal trainer: it knows your training history, reads your body metrics, pulls from a curated fitness knowledge base, and answers questions grounded in actual data — not hallucinated advice.

Built on Telegram. Powered by a hand-rolled ReAct agent loop, a multi-tier RAG pipeline, and a third-party fitness platform as the operational backend.

---

## The Problem

Generic AI chatbots give generic fitness advice. A real PT remembers your last session, knows your current program, notices you've been skipping leg day, and adjusts recommendations to *your* body metrics and goals — not a theoretical average person.

This project is an attempt to build that: an agent that reasons over a student's actual data and a grounded knowledge base before saying anything.

---

## Architecture

```
Student (Telegram)
        │
        ▼
  Telegram Gateway
        │
        ▼
  ReAct Agent Loop  ←──── System Prompt + Safety Guardrails
        │
   ┌────┴────┐
   │  Tools  │
   └────┬────┘
        │
   ┌────┴──────────────────────┐
   │                           │
   ▼                           ▼
Fitness Platform         Knowledge Layer
(profile, program,       (ChromaDB + Tier 2)
 training log,                 │
 body metrics,           ┌─────┴──────┐
 meal plan)              │  Ingest    │
                         │  Pipeline  │
                         └─────┬──────┘
                               │
                    ┌──────────┴────────────┐
                    │                       │
                    ▼                       ▼
              Text PDFs            Scanned PDFs
           (PyMuPDF +            (PaddleOCR PP-Structure
            pdfplumber)           + Vision LLM fallback)
```

### Agent Loop — Hand-Built ReAct

No LangChain. No AutoGPT wrapper. The ReAct loop is ~200 lines of Python with:

- **Max iterations + token budget** enforced before LLM is called, not after
- **Output filter** catches unsafe responses (injury diagnosis, medical advice, PEDs outside harm-reduction framing) before they reach the student
- **Tool timeout** per call — one slow external API call doesn't stall the whole turn
- **Student isolation** enforced at the data layer — every DB query, cache key, and tool call is partitioned by `student_id`

### Knowledge Layer — Three Tiers

Instead of dumping raw PDF text into a vector store, the knowledge is organized into layers:

| Tier | What it is | How it's queried |
|------|-----------|-----------------|
| **Tier 2** | Per-document LLM-synthesized markdown summaries | Direct retrieval, used for broad questions |
| **Tier 3** | Semantically chunked raw content in ChromaDB | Vector search, used for specific questions |

The retriever decides which tier to hit based on query type before calling the LLM. This avoids sending full raw chunks for questions that a summary can already answer.

**Advanced chunking (Phase 5.1):** Tier 3 now supports three interchangeable chunking strategies:
- **Heading-based** (baseline): split by heading/section boundaries.
- **Semantic chunking**: detect topical shifts using embedding similarity between sentence groups.
- **Parent-child retrieval**: search over dense child chunks, then return larger parent context for better answer grounding.

Ingestion dispatches by `settings.chunking_strategy`, and strategy quality can be compared with side-by-side RAG evaluation before picking a production default.

**Conflict detection:** When a new document is ingested, cosine similarity scan identifies candidate contradictions with existing knowledge. A secondary LLM call verifies whether the conflict is real and logs it for manual review. The pipeline catches things like two sources disagreeing on optimal protein intake ranges.

### PDF Ingestion Pipeline

Two paths depending on whether the page is text-based or scanned, detected per-page (not per-file — hybrid PDFs are common):

**Text pages** → PyMuPDF block extraction → pdfplumber table detection → merge by reading order → chunk by heading/section

**Scanned pages** → render at 300 DPI → PaddleOCR PP-StructureV2 layout analysis → separate handling per zone type:
- `title` → heading hierarchy detection from bounding box height
- `table` → HTML output → markdown table conversion with column validation
- `text`/`list` → OCR text extraction with confidence scoring
- `figure` → positional marker `[IMAGE: page N, position ...]`

For pages where PP-Structure confidence is low, a Vision LLM fallback (Vintern-1B-v3_5, served via FastAPI) performs full-page OCR with a structured prompt that outputs RAG-ready markdown directly.

---

## Tech Stack

| Layer | Choice | Why |
|-------|--------|-----|
| Agent framework | Hand-rolled ReAct | Full control over iteration limits, token budget, tool error recovery |
| LLM | OpenAI-compatible API | Swap-friendly interface — model is config, not code |
| Conversation channel | Telegram (python-telegram-bot) | No mobile app needed, students already use it |
| Fitness platform | REST API integration | Handles workout delivery, client tracking, and data collection |
| Vector store | ChromaDB | Persistent, local-first, no infra required |
| Embeddings | sentence-transformers (`BAAI/bge-m3`) | Strong cross-lingual retrieval for EN/VI corpora |
| PDF text extraction | PyMuPDF + pdfplumber | PyMuPDF for speed, pdfplumber for table bbox detection |
| Layout-aware OCR | PaddleOCR PP-StructureV2 | Detects text/table/figure/title zones, table → HTML |
| Vision OCR fallback | Vintern-1B-v3_5 (FastAPI server) | Handles fully scanned pages, dynamic tiling for quality |
| Database | SQLite + SQLAlchemy async + Alembic | Simple ops, async-native, proper migrations |
| Runtime | Python 3.11, fully async | `asyncio` throughout, no blocking calls on the event loop |

---

## Project Structure

```
source/
├── pt_agent/
│   ├── agent/
│   │   ├── react_loop.py          # Core ReAct implementation
│   │   ├── coaching_flow.py       # Coaching conversation orchestration
│   │   ├── coach_draft_loop.py    # Draft-then-filter response pattern
│   │   ├── onboarding_flow.py     # New student intake
│   │   ├── knowledge_tools.py     # search_knowledge tool wired to retriever
│   │   ├── output_filter.py       # Safety guardrails on all responses
│   │   └── system_prompt.py       # Coaching identity + health disclaimers
│   ├── knowledge/
│   │   ├── chunker.py             # Heading-based PDF chunking
│   │   ├── semantic_chunker.py    # Embedding-driven semantic break detection
│   │   ├── parent_child_chunker.py # Parent-child chunk generation with cross-link metadata
│   │   ├── embedder.py            # Async SentenceTransformer wrapper
│   │   ├── store.py               # ChromaDB add/query/scan interface
│   │   ├── retriever.py           # Tier 2/3 routing + search
│   │   ├── tier2_generator.py     # LLM-synthesized per-doc summaries
│   │   ├── conflict_detector.py   # Cosine scan + LLM verification
│   │   ├── vision.py              # Vision LLM for PDF diagram description
│   │   └── spool.py               # Async streaming ingest buffer
│   ├── bot/
│   │   ├── handlers.py            # Telegram update handlers
│   │   └── markdown.py            # MarkdownV2 escaping
│   └── db/
│       ├── models.py              # Student, onboarding, coaching state
│       └── session.py             # Async SQLAlchemy session management
├── scripts/
│   ├── ingest.py                  # CLI: python ingest.py --file doc.pdf
│   ├── ocr_server.py              # FastAPI Vision OCR server (Vintern)
│   └── eval/
│       ├── eval_retrieval.py      # Hit-rate evaluation against Q&A dataset
│       ├── eval_ragas.py          # Programmatic RAGAS eval entrypoint
│       └── compare_strategies.py  # A/B compare heading vs semantic vs parent-child
└── ocr_pipeline/                  # Standalone scanned PDF batch processor
    ├── detector.py
    ├── ocr_extractor.py
    ├── text_extractor.py
    ├── post_processor.py
    └── main.py                    # CLI: python -m ocr_pipeline --input ./books --output ./extracted
```

---

## Build Phases

| Phase | Description | Status |
|-------|-------------|--------|
| 1 — Foundation | LLM auth, student isolation, system prompt, safety guardrails | ✅ Done |
| 2 — Student Onboarding | Telegram bot, ReAct loop, fitness platform write APIs, intake flow | ✅ Done |
| 3 — Coaching with Fitness Platform Data | 5 read tools wired to agent for data-grounded coaching | ✅ Done |
| 4 — Knowledge Layer | RAG pipeline, ChromaDB, Tier 2 summaries, conflict detection | ✅ Done |
| 5 — Full MVP Integration | End-to-end coaching: Q&A + nutrition + program explanation | ✅ Done |
| 5.1 — RAG Evaluation & Advanced Chunking | Semantic + parent-child chunking, strategy-dispatched ingestion, A/B eval | ✅ Done |
| 6 — Ops + Review | Conversation logging, PT review interface, cost tracking | 🔄 Planned |
| 7 — Proactive Coaching | Cron-driven pattern detection, proactive Telegram nudges | 🔄 Planned |

---

## Engineering Decisions Worth Noting

**Why not use LangChain/LlamaIndex?**
The agent loop, tool dispatch, token budget, and iteration limits need to behave exactly as specified — not as a framework decides. When something goes wrong mid-conversation it's much easier to debug 200 lines of your own code than a framework's abstraction stack. The RAG pipeline is also custom: the tier routing logic, conflict detection, and streaming ingest wouldn't map cleanly to off-the-shelf components.

**Why integrate an existing fitness platform instead of building a workout tracker?**
A mature fitness platform already handles workout programming, client tracking, and mobile delivery. Building that from scratch would be months of work orthogonal to the actual problem (the intelligence layer). The right call was to use what exists and focus on the agent.

**Why a separate OCR server?**
Vision inference is memory-heavy and slow. Isolating it behind a FastAPI endpoint means the main ingest pipeline doesn't need GPU dependencies, the OCR server can run on a separate process or machine, and the interface is a simple HTTP POST regardless of what model is behind it.

---

## Running Locally

```bash
# Clone and install
cd source
pip install -e ".[dev]"

# Configure
cp .env.example .env
# Fill in: llm_host, llm_api_key, telegram_bot_token, fitness platform credentials

# Run migrations (optional; app startup now auto-runs `alembic upgrade head`)
alembic upgrade head

# Start the bot
python -m pt_agent.app

# Select chunking strategy in config first (`heading`, `semantic`, `parent_child`)
# then ingest with strategy-dispatched pipeline
python scripts/ingest.py --file "Starting Strength.pdf"

# Process spool into Chroma + Tier 2
python scripts/worker.py --concurrency 1

# Tier 2 polish knobs (optional):
# TIER2_POLISH_ENABLED=true|false
# TIER2_POLISH_BATCH_MAX_WORDS=1200
# TIER2_POLISH_MAX_RETRIES=2

# IMPORTANT: if `embedding_model` changes, purge and re-ingest from scratch
rm -rf ./knowledge/chroma ./knowledge/tier2/*
# then run ingest + worker again

# Evaluate retrieval quality (NSCA-only example + diagnostics export)
python scripts/eval/eval_retrieval.py \\
  --qa-file scripts/eval/nsca_eval.json \\
  --source-doc nsca-essentials-of-personal-training-2nd-edition \\
  --report-json knowledge/reports/nsca_eval.json \\
  --report-md knowledge/reports/nsca_eval.md

# Compare chunking strategies (A/B report + winner recommendation)
python scripts/eval/compare_strategies.py

# Run OCR Vision server (optional, for scanned PDFs)
pip install -e ".[ocr]"
python scripts/ocr_server.py --device mps --port 8100
```

---

## Tests

```bash
pytest                    # Full suite
pytest tests/test_react_loop.py    # Agent loop
pytest tests/test_retriever.py     # Knowledge retrieval
pytest tests/test_embedder.py      # Embedding pipeline
pytest tests/test_compare_strategies.py     # Strategy comparison logic
pytest tests/test_ingest_routing.py         # Ingestion dispatch by strategy
pytest tests/test_parent_child_retrieval.py # Parent-child resolution flow
```

The test suite uses real async fixtures throughout. No mocked databases — test isolation is enforced by in-memory SQLite instances spun up per test, matching how production isolation actually works.
