from __future__ import annotations

import numpy as np
import requests

from .agents import align_terms_with_umls, deterministic_advisory, fetch_pubmed, run_advisory_agent
from .models import Evidence, PipelineResult, SCENARIOS
from .scoring import calculate_l3_norm, classify_mode, score_evidence
from .storage import persist_result, read_ledger


def run_pipeline(
    query: str,
    pubmed_limit: int,
    deepseek_api_key: str,
    umls_api_key: str,
) -> PipelineResult:
    logs = [
        "[Ingestion] Multi-source architecture active; querying PubMed as the implemented clinical/biomedical source.",
        "[Name alignment] UMLS concept normalization enabled." if umls_api_key else "[Name alignment] UMLS key not provided; skipping concept normalization.",
    ]
    evidence = fetch_pubmed(query, pubmed_limit)
    if not evidence:
        evidence = [
            Evidence(
                "Open-source query",
                "No PubMed records returned",
                "The pipeline ran successfully but did not retrieve PubMed evidence for this query. Other source connectors can be added for regulatory, market, and supply-chain streams.",
            )
        ]
    evidence = align_terms_with_umls(evidence, umls_api_key)
    scores = score_evidence(evidence)
    daily_score = calculate_l3_norm(list(scores.values()))
    ledger = read_ledger()
    recent_scores = ledger["daily_score"].tail(6).tolist() + [daily_score]
    sma_7d = float(np.mean(recent_scores))
    delta = abs(daily_score - sma_7d)
    mode = classify_mode(scores, delta)
    try:
        synthesis, action, advisory_log = run_advisory_agent(evidence, mode, delta, deepseek_api_key)
    except requests.RequestException as exc:
        synthesis, action = deterministic_advisory(evidence, scores, mode, delta)
        advisory_log = f"[Advisory agent] DeepSeek call failed; deterministic fallback used. Reason: {exc}"
    logs.extend(
        [
            "[Dual storage] Structured scores are written to SQLite risk_ledger.",
            "[Evidence anchoring] Raw titles, abstracts, URLs, and UMLS concepts are written to evidence_store.",
            "[Vector DB] Evidence embeddings are written to local SQLite vector index.",
            f"[L3 engine] Aggregated daily score: {daily_score:.1f}.",
            f"[SMA delta] Dynamic baseline: {sma_7d:.1f}; delta: {delta:.1f}; mode: {mode}.",
            "[Single-call flow] Advisory synthesis is grounded in stored evidence anchors.",
            advisory_log,
        ]
    )
    persist_result(query, mode, scores, daily_score, sma_7d, delta, evidence, live_run=True)
    return PipelineResult(mode, query, scores, daily_score, sma_7d, delta, synthesis, action, evidence, logs, True)


def run_scenario(key: str) -> PipelineResult:
    scenario = SCENARIOS[key]
    ledger = read_ledger()
    daily_score = calculate_l3_norm(list(scenario.scores.values()))
    recent_scores = ledger["daily_score"].tail(6).tolist() + [daily_score]
    sma_7d = float(np.mean(recent_scores))
    delta = abs(daily_score - sma_7d)
    persist_result(scenario.query, scenario.mode, scenario.scores, daily_score, sma_7d, delta, scenario.evidence, live_run=False)
    logs = [
        "[Replay] Final presentation scenario loaded.",
        "[Dual storage] Scenario evidence written to local SQLite for reproducible review.",
        "[Vector DB] Scenario evidence embedded into local vector index.",
        f"[L3 engine] Aggregated daily score: {daily_score:.1f}.",
        f"[SMA delta] Dynamic baseline: {sma_7d:.1f}; delta: {delta:.1f}; mode: {scenario.mode}.",
    ]
    return PipelineResult(
        scenario.mode,
        scenario.query,
        scenario.scores,
        daily_score,
        sma_7d,
        delta,
        scenario.synthesis,
        scenario.action,
        scenario.evidence,
        logs,
        False,
    )
