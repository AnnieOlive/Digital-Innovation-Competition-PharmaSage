from __future__ import annotations

import numpy as np

from .models import Evidence


KEYWORDS = {
    "Clinical": [
        "clinical",
        "trial",
        "phase",
        "patient",
        "safety",
        "adverse",
        "efficacy",
        "suspended",
        "hold",
        "endpoint",
    ],
    "Regulatory": [
        "fda",
        "ema",
        "approval",
        "regulatory",
        "audit",
        "warning",
        "inspection",
        "guidance",
        "compliance",
    ],
    "Market": [
        "market",
        "competitor",
        "pricing",
        "launch",
        "sales",
        "forecast",
        "commercial",
        "reimbursement",
    ],
    "Supply Chain": [
        "supplier",
        "manufacturing",
        "capacity",
        "api",
        "shortage",
        "production",
        "quality",
        "batch",
    ],
}


def calculate_l3_norm(scores: list[float]) -> float:
    values = np.array(scores, dtype=float)
    return float(np.clip(np.power(np.sum(np.power(values, 3)), 1 / 3), 0, 100))


def score_evidence(evidence: list[Evidence]) -> dict[str, float]:
    text = " ".join([item.title + " " + item.text for item in evidence]).lower()
    scores = {}
    for dimension, keywords in KEYWORDS.items():
        hits = sum(text.count(keyword) for keyword in keywords)
        scores[dimension] = min(100.0, 8.0 + hits * 12.0)
    if any(word in text for word in ["suspended", "hold", "severe adverse", "black box"]):
        scores["Clinical"] = max(scores["Clinical"], 92.0)
    if any(word in text for word in ["shortage", "production drop", "capacity"]):
        scores["Supply Chain"] = max(scores["Supply Chain"], 45.0)
    return scores


def classify_mode(scores: dict[str, float], delta: float) -> str:
    if max(scores.values()) >= 90:
        return "Mode 2"
    high_dimensions = sum(1 for value in scores.values() if value >= 35)
    if delta >= 25 or high_dimensions >= 2:
        return "Mode 1"
    return "Stable"
