from __future__ import annotations

import xml.etree.ElementTree as ET

import requests

from .models import Evidence
from .scoring import score_evidence


PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
UMLS_SEARCH = "https://uts-ws.nlm.nih.gov/rest/search/current"
DEEPSEEK_CHAT = "https://api.deepseek.com/chat/completions"


def fetch_pubmed(query: str, limit: int) -> list[Evidence]:
    search_response = requests.get(
        PUBMED_ESEARCH,
        params={"db": "pubmed", "term": query, "retmode": "json", "retmax": limit},
        timeout=20,
    )
    search_response.raise_for_status()
    ids = search_response.json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    fetch_response = requests.get(
        PUBMED_EFETCH,
        params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml"},
        timeout=30,
    )
    fetch_response.raise_for_status()
    root = ET.fromstring(fetch_response.text)

    evidence = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//PMID") or ""
        title_node = article.find(".//ArticleTitle")
        title = "".join(title_node.itertext()) if title_node is not None else "Untitled PubMed record"
        abstract_parts = [" ".join(node.itertext()) for node in article.findall(".//AbstractText")]
        abstract = " ".join(part.strip() for part in abstract_parts if part.strip())
        if not abstract:
            abstract = "No abstract available from PubMed for this record."
        evidence.append(
            Evidence(
                source="PubMed",
                title=title,
                text=abstract,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
            )
        )
    return evidence


def align_terms_with_umls(evidence: list[Evidence], api_key: str, max_terms: int = 6) -> list[Evidence]:
    if not api_key:
        return evidence

    candidate_terms = []
    for item in evidence:
        words = [word.strip(".,;:()[]").lower() for word in item.title.split()]
        candidate_terms.extend([word for word in words if len(word) > 5])

    aligned: dict[str, tuple[str, str]] = {}
    for term in list(dict.fromkeys(candidate_terms))[:max_terms]:
        try:
            response = requests.get(
                UMLS_SEARCH,
                params={"string": term, "apiKey": api_key, "pageSize": 1},
                timeout=15,
            )
            response.raise_for_status()
            results = response.json().get("result", {}).get("results", [])
            if results:
                aligned[term] = (results[0].get("name", term), results[0].get("ui", ""))
        except requests.RequestException:
            continue

    if not aligned:
        return evidence

    enriched = []
    for item in evidence:
        matched_term = ""
        matched_cui = ""
        for original, (name, cui) in aligned.items():
            if original in item.title.lower() or original in item.text.lower():
                matched_term = name
                matched_cui = cui
                break
        enriched.append(
            Evidence(
                source=item.source,
                title=item.title,
                text=item.text,
                url=item.url,
                term=matched_term,
                cui=matched_cui,
            )
        )
    return enriched


def deterministic_advisory(
    evidence: list[Evidence],
    scores: dict[str, float],
    mode: str,
    delta: float,
) -> tuple[str, str]:
    top_dimension = max(scores, key=scores.get)
    if mode == "Mode 2":
        synthesis = (
            f"A severe {top_dimension.lower()} signal dominates the current evidence set. "
            f"The L3 total and delta index ({delta:.1f}) justify immediate review even before more historical data is added."
        )
        action = "Escalate the evidence package for immediate expert review and compare it with internal asset exposure."
    elif mode == "Mode 1":
        active = [name for name, score in scores.items() if score >= 35]
        synthesis = (
            f"Multiple dimensions are elevated ({', '.join(active)}), creating a resonance-risk pattern. "
            f"The signal is not a single catastrophic event, but the combined pressure moves beyond the SMA baseline."
        )
        action = "Ask the R&D strategy team to review timeline, regulatory, and supply-chain dependencies tied to the evidence."
    else:
        synthesis = "The retrieved open-source evidence remains close to the dynamic baseline and is logged without escalation."
        action = "Keep monitoring and wait for stronger corroborating signals."
    if evidence:
        synthesis += f" Primary anchor: {evidence[0].title}"
    return synthesis, action


def call_deepseek(
    evidence: list[Evidence],
    scores: dict[str, float],
    mode: str,
    delta: float,
    api_key: str,
) -> tuple[str, str]:
    if not api_key:
        return deterministic_advisory(evidence, scores, mode, delta)

    evidence_block = "\n\n".join(
        f"Source: {item.source}\nTitle: {item.title}\nText: {item.text[:900]}\nURL: {item.url}"
        for item in evidence[:6]
    )
    prompt = f"""
    You are PharmaSage, an R&D risk-monitoring advisory agent.
    Use only the anchored evidence below. Do not invent company-private pipeline data.

    Alert mode: {mode}
    Delta shock index: {delta:.1f}
    Scores: {scores}

    Evidence:
    {evidence_block}

    Return two short sections:
    Synthesis: one paragraph on the risk pattern.
    Recommended action: one concrete next step for an R&D strategy team.
    """
    response = requests.post(
        DEEPSEEK_CHAT,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
        timeout=45,
    )
    response.raise_for_status()
    payload = response.json()
    content = payload.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
    if not content:
        return deterministic_advisory(evidence, scores, mode, delta)
    synthesis = content
    action = "Review anchored evidence and validate against internal pipeline exposure."
    if "Recommended action:" in content:
        before, after = content.split("Recommended action:", 1)
        synthesis = before.replace("Synthesis:", "").strip()
        action = after.strip()
    return synthesis, action


def run_advisory_agent(
    evidence: list[Evidence],
    mode: str,
    delta: float,
    deepseek_api_key: str,
) -> tuple[str, str, str]:
    scores = score_evidence(evidence)
    try:
        synthesis, action = call_deepseek(evidence, scores, mode, delta, deepseek_api_key)
        log = "[Advisory agent] DeepSeek synthesis completed." if deepseek_api_key else "[Advisory agent] DeepSeek key not provided; deterministic advisory used."
    except requests.RequestException as exc:
        synthesis, action = deterministic_advisory(evidence, scores, mode, delta)
        log = f"[Advisory agent] DeepSeek call failed; deterministic fallback used. Reason: {exc}"
    return synthesis, action, log
