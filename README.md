# PharmaSage

Dynamic Risk Monitoring Station for Pharmaceutical R&D  
NYU Shanghai Digital Innovation Challenge Track #03 - Henlius

This is the DIC project done by team PharmaSage: Yanyue Guo, Ziyue He, Xiangxiang Hu, Mincheng Shen, and Xiwen Yu. Names are listed in alphabetical order.

## Overview

PharmaSage is a live-capable multi-agent prototype for pharmaceutical R&D risk monitoring. It was built for a competition setting to show how chaotic externalities can be captured, scored through a deterministic pipeline, anchored in dual storage, and synthesized into an R&D advisory brief with a single LLM call.

The poster-level architecture centers on anti-hallucination dual storage, deterministic anchoring, L3 norm signal amplification, SMA-delta anomaly detection, SQL + vector DB retrieval, and a cost/latency-optimized single-call advisory flow. The public GitHub demo implements PubMed as the live clinical/biomedical data source; regulatory, market, and supply-chain streams are represented through replay evidence and can be connected through source-specific APIs, web feeds, company databases, or curated evidence packages. The app can align biomedical terms through UMLS when an API key is provided and call DeepSeek for grounded advisory synthesis.

The final presentation described the system as a LangGraph-powered multi-agent orchestration. This public repository preserves the same agent-node boundaries in portable modular Python (`pipeline.py`, `agents.py`, `storage.py`, `scoring.py`, and `vector_db.py`) so the demo can run without requiring additional orchestration infrastructure.

The main limitation is data access, not the pipeline design. Without company-provided product pipelines, competitor mappings, private industry data, or historical labeled risk outcomes, the prototype cannot make fully company-specific predictions. The final presentation scenarios are included as reproducible replays to demonstrate the complete flow when private enterprise data is unavailable.

## What the App Does

- Models chaotic externalities across clinical, regulatory, market, and supply-chain streams.
- Uses a synchronous deterministic pipeline instead of isolated event scoring.
- Implements anti-hallucination dual storage:
  - SQL ledger for structured risk scores and baselines
  - raw evidence anchors plus local vector retrieval for grounded synthesis
- Implements PubMed live ingestion for the public clinical/biomedical stream.
- Supports replay evidence for regulatory, market, and supply-chain streams when private or source-specific feeds are unavailable.
- Optionally aligns biomedical terms with UMLS concepts.
- Scores evidence across four R&D risk dimensions:
  - Clinical
  - Regulatory
  - Market
  - Supply Chain
- Aggregates risk with an L3 norm to amplify outlier signals.
- Compares the current score with an SMA-7 dynamic baseline.
- Classifies two alert modes:
  - Mode 1: resonance risk from multiple medium-intensity signals
  - Mode 2: flash alert from one severe single-point shock
- Stores results in SQLite:
  - `risk_ledger` for structured scores and deltas
  - `evidence_store` for raw evidence anchors
  - optional SQLite FTS search over stored evidence when supported by the local Python build
- Builds a local vector index:
  - `evidence_vectors` stores deterministic text embeddings for each evidence item
  - vector search returns cosine-similar evidence anchors for follow-up review
- Uses DeepSeek for single-call advisory synthesis when a key is provided.
- Falls back to deterministic advisory text when no LLM key is available.

## Architecture

```mermaid
flowchart LR
    A["Chaotic externalities<br/>clinical, regulatory, market, supply chain"] --> B["Multi-Agent Orchestration"]
    B --> C["Synchronous deterministic pipeline<br/>structured scoring"]
    C --> D["L3 norm aggregation<br/>anti-dilution outlier focus"]
    D --> E["SMA-7 delta baseline<br/>dynamic anomaly detection"]
    C --> F["Anti-hallucination dual storage"]
    F --> G["SQL risk ledger"]
    F --> H["Vector DB + raw evidence anchors"]
    E --> I["Single LLM call<br/>DeepSeek advisory synthesis"]
    G --> I
    H --> I
    I --> J["Streamlit monitoring station<br/>zero alert fatigue + executive brief"]

    K["Public implementation detail:<br/>PubMed clinical adapter + optional UMLS"] --> B
```

## Agent Roles

The Streamlit app presents the workflow as a set of coordinated agents:

- Ingestion Agent: collects externalities across clinical, regulatory, market, and supply-chain streams; PubMed is the implemented public clinical adapter.
- Deterministic Scoring Agent: maps evidence into structured risk dimensions before any LLM synthesis.
- Dual-Storage Agent: writes structured scores to SQL and preserves raw evidence anchors for anti-hallucination review.
- Vector Retrieval Agent: embeds stored evidence into a local vector index for similarity search and future GraphRAG.
- Shock Engine: applies L3 aggregation and SMA-7 delta logic to detect resonance and flash risk.
- Advisory Agent: uses one grounded DeepSeek call for executive synthesis, with deterministic fallback.
- Terminology Enrichment: optionally aligns biomedical terms through UMLS when a key is available.

## API Keys

The app can run without keys, but live synthesis and terminology alignment improve when keys are provided.

```bash
set DEEPSEEK_API_KEY=your_deepseek_key
set UMLS_API_KEY=your_umls_key
```

You can also enter keys directly in the Streamlit sidebar.

PubMed access uses NCBI E-utilities and does not require an API key for basic usage. Regulatory, market, and supply-chain connectors are represented through replay evidence in this public version because they depend on source-specific APIs, web-access permissions, or company/private data access.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app creates a local SQLite database at:

```text
data/pharmasage.db
```

## Project Structure

```text
.
+-- app.py
+-- requirements.txt
+-- README.md
+-- .gitignore
+-- assets/
|   +-- Digital Poster.pdf
+-- pharmasage/
    +-- agents.py
    +-- models.py
    +-- pipeline.py
    +-- scoring.py
    +-- storage.py
    +-- ui.py
    +-- vector_db.py
```

The code is intentionally split into four working areas:

- `agents.py`: source ingestion, optional UMLS enrichment, and single-call DeepSeek advisory.
- `scoring.py`: L3 aggregation, SMA/delta alert logic, and risk-dimension scoring.
- `storage.py` + `vector_db.py`: SQLite ledger, evidence store, keyword search, and local vector search.
- `ui.py`: Streamlit dashboard, charts, evidence views, and final presentation replay controls.

## About SQL and Vector DB

This GitHub version includes a working SQL layer through SQLite. That is enough for a portable demo because it stores the risk ledger and evidence anchors without requiring a server.

The final poster mentions SQL and vector DB as part of the target architecture. This version implements both in a portable local form:

- SQL: `risk_ledger` and `evidence_store` tables in SQLite
- Keyword retrieval: SQLite FTS when supported by the local Python build
- Vector retrieval: deterministic hashing embeddings stored in `evidence_vectors`, with cosine-similarity search

The local vector DB is designed for demonstration and retrieval plumbing, not as a claim of state-of-the-art biomedical embeddings. A production vector layer could replace it with:

- Chroma or FAISS for a local vector index
- pgvector if the project uses PostgreSQL
- managed vector search if deployed in cloud infrastructure

The important engineering point is that the evidence anchoring and retrieval interfaces are already present, so the project can be upgraded to embedding-backed semantic retrieval or GraphRAG-style risk propagation without changing the full app flow.

## What Is Not Included

- Company-private product pipelines and asset dependencies
- Internal competitor mappings or proprietary market intelligence
- Production connectors for every regulatory, market, and supply-chain source
- Historical labeled outcomes for backtesting predictive accuracy
- Production authentication, deployment, and monitoring infrastructure

Those limitations are why the live system is best described as an open-source evidence monitoring prototype rather than a company-specific forecasting product. The four-stream architecture is present, but only the clinical/biomedical PubMed stream is implemented as a live public API connector in this repository.

## Final Presentation Replay

The app keeps the final presentation scenarios as replay buttons:

1. Normal monitoring
2. Mode 1 resonance risk
3. Mode 2 critical single-event alert

These replays are not fake replacements for the pipeline. They are controlled demonstrations of the same logic when real company data is unavailable.
