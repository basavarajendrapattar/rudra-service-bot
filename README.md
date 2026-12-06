# Rudra — The Service Bot

[![Rudra CI](https://github.com/basavarajendrapattar/rudra-service-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/basavarajendrapattar/rudra-service-bot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-zero%20external-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Rudra — The Service Bot** is an enterprise-grade, multi-organization, zero-dependency Python Generative AI Customer Service Platform for E-Commerce Businesses featuring SQLite WAL persistence, catalog & order tool calling, shipment tracking, policy-governed returns/refunds, a real-time Server-Sent Events (SSE) web UI (with Light & Dark mode), role-based portals, automated knowledge-base lifecycle management, multimodal OCR/PDF intake, SLA-aware support ticketing, metadata-governed RAG, multilingual sentiment & escalation handling, optional Gemini/OpenAI synthesis guardrails, and production security hardening.

> **Training Project Continuity & Evolution:** Rudra builds directly on the original Nullclass e-learning FAQ chatbot training project (`customer_service_chatbot_LLM` using [dataset.csv](samples/training_dataset/dataset.csv) and indexed in [training_faq_dataset.csv](samples/knowledge_base/training_faq_dataset.csv)). It upgrades the single-page Streamlit + Google PaLM + static FAISS prototype into a zero-dependency enterprise platform with automated KB versioning/monitoring, multimodal OCR/PDF intake, business-hours SLA ticketing, temporal & RBAC RAG, multilingual sentiment/sessions, and a role-isolated SaaS web application.

| Capability | Original Training Prototype (`customer_service_chatbot_LLM`) | Upgraded Rudra Platform |
|---|---|---|
| **Dataset** | `dataset.csv` (75 Nullclass course/BI/SQL Q&A pairs) | Same `dataset.csv` preserved & auto-indexed alongside policy/troubleshooting docs |
| **KB Management** | Manual Streamlit rebuild button, no versioning | Incremental SHA-256 updates, dedup, quarantine, quality gates, retries & 5m auto-rollback |
| **Modalities** | Text only | Messages, PDFs, invoices, screenshots & product photos with OCR, blur & conflict checks |
| **Support Ops** | None | Ticket conversion, P1–P4 priority, weekend/holiday SLA tracking & masked handoffs |
| **RAG & Security** | Unfiltered FAISS similarity | Pre-retrieval RBAC, temporal date resolution, citations, injection block & PII masking |
| **Languages & Tone** | English only, no escalation | 4+ languages, mixed-language & typo handling, sarcasm/high-risk escalation & 30m/24h sessions |

---

## Architecture Overview

```mermaid
flowchart LR
  UI["Rudra Web UI (Role-Based SaaS)"] <-->|REST + SSE| SRV["ThreadingHTTPServer (kb_pipeline/server.py)"]
  SRV --> RBAC["AccessController (RBAC + Token Auth)"]
  SRV --> BUS["EventBus (Per-Role SSE Stream)"]
  SRV --> PIPE["KnowledgeBasePipeline"]
  PIPE --> ING["Incremental Ingestion + Quarantine + Versioning"]
  PIPE --> QG["Pre-Activation Quality Gate + 5m Auto-Rollback"]
  PIPE --> RAG["Metadata RAG (Auth, Temporal, Citations, Claims)"]
  PIPE --> MM["Multimodal OCR/PDF + Blur Check + 30s Queue + Retention"]
  PIPE --> TKT["Ticket Converter + Business-Hours SLA + Skill Router"]
  PIPE --> ML["Multilingual NLU + Sentiment + 15m/30m/24h Lifecycle"]
```

---

## Key Capabilities

1. **Knowledge Base Update & Monitoring Pipeline** (`kb_pipeline/ingestion.py`, `versioning.py`, `quality.py`, `scheduler.py`, `monitoring.py`)
   - Incremental SHA-256 ingestion (new/modified/removed only), exact & near-duplicate detection, and quarantine with `.meta.json` sidecars for invalid or prompt-injected files.
   - Immutable snapshots (`v1`, `v2`, ...) with SHA-256 checksum verification and manual/auto rollback.
   - Pre-activation quality evaluation rejecting accuracy or grounding regressions.
   - Configurable daily schedules, 15/30/60-minute failure retries, maintenance-window-gated activation, and automatic rollback if health checks fail within 5 minutes.
2. **Multimodal Attachment Analysis** (`kb_pipeline/media.py`, `ocr.py`, `extraction.py`, `multimodal.py`, `queue.py`, `retention.py`)
   - Analyses messages, screenshots, invoices, PDFs (`FlateDecode` stream parser + optional `tesseract`/`pdftotext`), and product images.
   - Validates magic bytes, blocks unsafe payloads (`/JavaScript`, `/Launch`, spoofed executables), detects hidden instructions in PNG/JPEG metadata and OCR text, and checks image sharpness via Laplacian variance.
   - Moves requests exceeding 30 seconds into a background queue with customer notifications and deletes uploaded files after retention expiry.
3. **Support Ticket & SLA Workflow** (`kb_pipeline/tickets.py`)
   - Converts unresolved conversations into structured tickets, requests missing mandatory details, calculates priority (`P1`–`P4`) from severity/sentiment/wait time/impact, routes by agent skills/availability/workload/business hours, excludes weekends & holidays from SLA calculations, warns at 75%, auto-escalates on breach, supports runtime SLA changes, deduplicates, groups related issues, splits unrelated issues, and produces masked handoff summaries.
4. **Metadata-Aware RAG Assistant** (`kb_pipeline/rag.py`)
   - Stores `doc_version`, `product`, `region`, `access_level`, `effective_date`, and `expiry_date`.
   - Enforces pre-retrieval access filtering, ignores future/expired policies on current queries while resolving active historical policies by date, selects the latest applicable policy on conflicts, flags ambiguous scopes, verifies claims, strips embedded document prompt injections, and attaches source citations to every factual answer.
5. **Multilingual NLU, Sentiment & Session Lifecycle** (`kb_pipeline/sentiment.py`, `multilingual.py`)
   - Supports English + configurable additional languages (`es`, `fr`, `de`, plus `pt`, `hi`), mixed-language turns, language switching, fuzzy spelling correction, transliterations, multi-request splitting, and mid-conversation corrections while preserving names, order IDs, dates, and product codes.
   - Identifies `positive`, `neutral`, `negative`, `frustrated`, `urgent`, and `sarcastic` sentiment; adjusts tone without altering policies; escalates repeated negative turns, calm high-risk issues (account compromise, duplicate payment, legal threats), and >15-minute unresolved negative threads; routes after-hours urgent issues to an on-call queue and normal ones to the next working day.
   - Retains 10+ message context per isolated customer session, ends inactive sessions after 30 minutes, restores summaries within 24 hours, and starts fresh after 24 hours.
6. **Rudra Web UI & Real-Time SSE API** (`kb_pipeline/server.py`, `kb_pipeline/web/`)
   - ChatGPT/Gemini-style **Ask Rudra** experience with starter prompts, attachments, streaming SSE responses, and role-isolated portals:

| Role | Default Portal | Available Capabilities |
|---|---|---|
| `customer` (`chatbot_user`) | **Customer Portal** (`Ask Rudra`) | Chat with Rudra, attach files, rate CSAT, view **only** own recent chats |
| `viewer` | **Analyst** (`Overview`) | Read-only Overview, Live Conversations, History, AI Analytics |
| `editor` | **KB Editor** (`Knowledge Base`) | Upload KB docs, run quality checks, Overview & Analytics |
| `operator` | **Support Operator** (`Live Conversations`) | Live agent replies, escalations, tickets, KB activation/rollback, audit log, CSV/MD exports |
| `admin` | **Admin Console** (`Overview`) | Full access including Bot Configuration, SLA policy editor & user management |

---

## Quick Start

### 1. Run Locally (Zero External Dependencies)

```bash
# Clone the repository
git clone https://github.com/basavarajendrapattar/rudra-service-bot.git
cd rudra-service-bot

# Seed sample KB docs & start Rudra server + Web UI
mkdir -p kb_data
cp samples/config.example.json kb_data/config.json
python3 -m kb_pipeline --config kb_data/config.json serve --seed --host 127.0.0.1 --port 8080
```

Open **`http://127.0.0.1:8080`** in your browser:
- Starts cleanly in **Customer Portal** (no login friction in local demo mode).
- Click **Switch** in the bottom-left sidebar to explore other portals using built-in demo credentials:
  - `admin` / `rudra-admin`
  - `operator` / `rudra-ops`
  - `editor` / `rudra-editor`
  - `viewer` / `rudra-viewer`
  - `customer` / `rudra-user`

### 2. Run with Docker

```bash
docker build -t rudra-service-bot .
docker run -p 8080:8080 rudra-service-bot
```

### 3. Run the Test Suite

```bash
python3 -m unittest discover -s tests -v
```

### 4. Optional Production Environment Variables

```bash
# Lock down demo auto-login & inject custom tokens in production
export RUDRA_REQUIRE_TOKENS=true
export RUDRA_ADMIN_TOKEN="your-strong-admin-secret"
export RUDRA_OPS_TOKEN="your-strong-ops-secret"

# Optional native Google Gemini AI (query comprehension, grounded replies & Vision OCR)
export GEMINI_API_KEY="AIza..."
export GEMINI_MODEL="gemini-2.0-flash"

# Or any OpenAI-compatible endpoint (falls back to deterministic BM25 when unset)
export RUDRA_LLM_API_KEY="sk-..."
export RUDRA_LLM_ENDPOINT="https://api.openai.com/v1/chat/completions"
export RUDRA_LLM_MODEL="gpt-4o-mini"
```

---

## Internship Tasks Verification Matrix

| Module / Task | Implemented Capabilities | Test Suite |
|---|---|---|
| **1. KB Update & Monitoring Pipeline** | Incremental SHA-256 ingestion, exact & near-duplicate detection, quarantine, immutable snapshots, quality gate, configurable schedule, 15/30/60m retries, maintenance window, 5m auto-rollback, RBAC, injection/PII guardrails, Prometheus metrics & audit log | [test_kb_pipeline.py](tests/test_kb_pipeline.py) |
| **2. Multimodal Intake & OCR** | Messages, screenshots, invoices, PDFs & product images; OCR entity comparison (`ORD`, dates, amounts, SKUs, error codes); blur & mismatch clarification; safe magic-byte/PDF/hidden-injection rejection; >30s background queue; retention purge | [test_multimodal.py](tests/test_multimodal.py) |
| **3. Structured Tickets & SLAs** | Unresolved thread conversion, missing mandatory info follow-up, priority matrix (`P1`–`P4`), skill/availability/workload/hours routing, weekend/holiday-aware SLAs, 75% warning & breach escalation, runtime SLA updates, dedup/grouping/splitting, masked handoffs | [test_tickets.py](tests/test_tickets.py) |
| **4. Metadata-Aware RAG Assistant** | Version, product, region, access level, effective & expiry metadata; pre-retrieval RBAC; current vs historical date queries; latest policy precedence; ambiguity clarification; mandatory citations; claim verification; embedded injection removal | [test_rag.py](tests/test_rag.py) |
| **5. Multilingual Sentiment & Escalation** | 6 sentiment states (`positive`, `neutral`, `negative`, `frustrated`, `urgent`, `sarcastic`), history trajectory, policy-safe tone adjustment, repeated negative & calm high-risk escalation, after-hours on-call vs next-day queues, >15m unresolved escalation | [test_sentiment_escalation.py](tests/test_sentiment_escalation.py) |
| **6. Multilingual Chat & Session Lifecycle** | Configurable `en` + 3–5 languages (`es`, `fr`, `de`, `pt`, `hi`), mixed-language & switching, entity preservation, 10+ turn isolation, fuzzy spelling & transliterations, multi-request splitting, corrections, 30m expiry & 24h summary restore | [test_multilingual.py](tests/test_multilingual.py) |
| **7. SaaS Web UI, SSE & Hardening** | Role-isolated Customer & Ops portals, Light/Dark mode, streaming SSE, MD/CSV/JSON exports, rate limiting, security headers, container OCR | [test_server.py](tests/test_server.py) |

---

## CLI Quick Reference

```bash
python3 -m kb_pipeline --config kb_data/config.json seed-demo
python3 -m kb_pipeline --config kb_data/config.json update
python3 -m kb_pipeline --config kb_data/config.json query "Do you provide any virtual internship?"
python3 -m kb_pipeline --config kb_data/config.json rag-ask "How do I fix ERR_502 on the learning portal?" --rag-dir kb_data/source_docs
python3 -m kb_pipeline --config kb_data/config.json multilingual-chat "Hola, quiero reembolso para ORD-123" --customer-id c1
python3 -m kb_pipeline --config kb_data/config.json sentiment-chat "My card was charged twice on ORD-123" --conv-id c1
python3 -m kb_pipeline --config kb_data/config.json create-ticket "Order ORD-123 failed with ERR_502" --customer-id c1 --email c1@example.com
python3 -m kb_pipeline --config kb_data/config.json evaluate-slas
python3 -m kb_pipeline --config kb_data/config.json health
python3 -m kb_pipeline --config kb_data/config.json metrics
```

---

## Project Structure

```text
├── .github/workflows/ci.yml      # GitHub Actions CI running unittest across Python 3.11–3.13
├── .gitignore                    # Excludes __pycache__, venvs, secrets, and runtime kb_data state
├── Dockerfile                    # Single-container deployment for cloud hosting (Render/Railway/Fly)
├── LICENSE                       # MIT License
├── pyproject.toml                # Package configuration & `kb-pipeline` entrypoint
├── README.md
├── kb_pipeline/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                    # CLI commands including `serve` and `seed-demo`
│   ├── clock.py                  # SystemClock & SimulatedClock
│   ├── config.py                 # PipelineConfig & validation
│   ├── models.py                 # Core dataclasses & exceptions
│   ├── security.py               # RBAC AccessController, PromptInjectionDetector, SensitiveDataMasker
│   ├── ingestion.py              # Incremental ingestor, deduplication & quarantine
│   ├── versioning.py             # Immutable snapshots, checksums & rollback
│   ├── quality.py                # Pre-activation accuracy & grounding gate
│   ├── scheduler.py              # Configurable schedule & 15/30/60-min retries
│   ├── retriever.py              # Grounded BM25 backend
│   ├── chatbot.py                # Chatbot runtime & confidence escalations
│   ├── monitoring.py             # MetricsCollector, Prometheus export & masked audit.jsonl
│   ├── media.py                  # Magic bytes, PNG/PGM blur detection & PDF stream parser
│   ├── ocr.py                    # BuiltinOCREngine & OCREngine protocol
│   ├── extraction.py             # Entity extraction & conflict detection
│   ├── queue.py                  # >30s background processing queue & notifications
│   ├── retention.py              # Upload retention & expiration deletion
│   ├── tickets.py                # Ticket conversion, business-hours SLAs & skill routing
│   ├── rag.py                    # Metadata-aware RAG, temporal policies & claim verifier
│   ├── sentiment.py              # Multilingual sentiment, calm high-risk & 15m escalation
│   ├── multilingual.py           # 4+ language switching, fuzzy/transliteration & 30m/24h sessions
│   ├── db.py                     # Thread-safe SQLite WAL persistence & declarative schema migrations
│   ├── orgs.py                   # Multi-organization registry, onboarding & strict tenant isolation
│   ├── commerce.py               # E-commerce domain engine (catalog, orders, shipments, cancellations, returns)
│   ├── ai_orchestrator.py        # Intent routing, grounded tool calling, prompt versioning & token telemetry
│   ├── api/                      # Modular `/api/v1/*` handlers (commerce, conversation ops, tickets, AI admin)
│   ├── pipeline.py               # Unified KnowledgeBasePipeline orchestrator
│   ├── server.py                 # ThreadingHTTPServer REST API + tenant-scoped SSE EventBus
│   └── web/                      # Modular SaaS ES frontend (app.js, js/api.js, customer_portal.js, org_dashboard.js, ai_admin.js)
├── samples/                      # Ecommerce KB (`ecommerce_kb/`), Nullclass KB (`knowledge_base/`), attachments & eval_cases
└── tests/                        # Multi-org, Commerce, AI/Ops v1, Pipeline, Multimodal, RAG, Tickets & UI suites
```
