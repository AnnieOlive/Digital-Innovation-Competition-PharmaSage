from __future__ import annotations

from dataclasses import dataclass


DIMENSIONS = ["Clinical", "Regulatory", "Market", "Supply Chain"]

AGENT_ROLES = [
    ("Ingestion Agent", "Collects externalities across clinical, regulatory, market, and supply-chain streams. PubMed is the implemented public clinical adapter."),
    ("Deterministic Scoring Agent", "Maps evidence into structured risk dimensions before any LLM synthesis."),
    ("Dual-Storage Agent", "Writes structured scores to SQL and preserves raw evidence anchors for anti-hallucination review."),
    ("Vector Retrieval Agent", "Embeds stored evidence into a local vector index for similarity search and future GraphRAG."),
    ("Shock Engine", "Applies L3 aggregation and SMA-7 delta logic to detect resonance and flash risk."),
    ("Advisory Agent", "Uses one grounded DeepSeek call for executive synthesis, with deterministic fallback."),
    ("Terminology Enrichment", "Optionally aligns biomedical terms through UMLS when a key is available."),
]


@dataclass(frozen=True)
class Evidence:
    source: str
    title: str
    text: str
    url: str = ""
    term: str = ""
    cui: str = ""


@dataclass(frozen=True)
class PipelineResult:
    mode: str
    query: str
    scores: dict[str, float]
    daily_score: float
    sma_7d: float
    delta: float
    synthesis: str
    action: str
    evidence: list[Evidence]
    logs: list[str]
    live_run: bool


@dataclass(frozen=True)
class Scenario:
    label: str
    mode: str
    query: str
    scores: dict[str, float]
    evidence: list[Evidence]
    synthesis: str
    action: str


SCENARIOS = {
    "stable": Scenario(
        label="Normal monitoring",
        mode="Stable",
        query="routine site approval generic manufacturing no major pipeline impact",
        scores={"Clinical": 6, "Regulatory": 14, "Market": 9, "Supply Chain": 5},
        evidence=[
            Evidence(
                "Regulatory feed (presentation replay)",
                "Routine manufacturing-site update",
                "A peer company received routine approval for a generic manufacturing site. No major clinical asset, launch milestone, or supply dependency is directly affected.",
            )
        ],
        synthesis="The signal remains inside the dynamic baseline. PharmaSage records the evidence but suppresses escalation to avoid alert fatigue.",
        action="Continue monitoring. No executive escalation required.",
    ),
    "resonance": Scenario(
        label="Mode 1 - Resonance risk",
        mode="Mode 1",
        query="API supplier production drop stricter FDA audit expectations Phase II delay risk",
        scores={"Clinical": 18, "Regulatory": 42, "Market": 28, "Supply Chain": 47},
        evidence=[
            Evidence(
                "Supply-chain feed (presentation replay)",
                "API production capacity pressure",
                "A supplier reports a 15 percent production drop, raising concern about batch preparation for a trial-stage asset.",
            ),
            Evidence(
                "Regulatory feed (presentation replay)",
                "Stricter Phase II audit expectations",
                "New review expectations increase documentation pressure near trial milestones.",
            ),
        ],
        synthesis="No single event is catastrophic, but the L3 norm amplifies combined supply-chain and regulatory pressure. The delta against the SMA-7 baseline indicates a resonance pattern.",
        action="Review alternative suppliers, verify audit-document readiness, and ask the R&D team to assess timeline exposure.",
    ),
    "flash": Scenario(
        label="Mode 2 - Critical single event",
        mode="Mode 2",
        query="Phase III clinical trial suspended severe adverse event comparable oncology asset",
        scores={"Clinical": 95, "Regulatory": 36, "Market": 18, "Supply Chain": 8},
        evidence=[
            Evidence(
                "Clinical feed (presentation replay)",
                "Phase III trial suspended after severe adverse event",
                "A comparable immuno-oncology asset is suspended immediately due to severe adverse events, potentially shifting regulatory safety expectations.",
            )
        ],
        synthesis="The clinical signal is severe enough to bypass normal delta filtering and trigger a zero-latency alert.",
        action="Escalate to executive review within one hour and begin safety-expectation tracking.",
    ),
}
