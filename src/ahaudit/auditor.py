"""Deterministic offline claim extractor and hallucination-risk classifier."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal

ClaimCategory = Literal["HECHO_CON_FUENTE", "INFERENCIA", "SUPOSICION_SIN_FUENTE"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]

_SIGNAL_WEIGHTS: dict[str, int] = {
    "authority_or_study": 22,
    "direct_quote": 18,
    "absolute_superlative": 16,
    "url_or_path": 14,
    "numeric_metric": 12,
    "date_or_year": 10,
}

_SIGNAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "numeric_metric",
        re.compile(
            r"(?:"
            r"\b\d+(?:[.,]\d+)?%"
            r"|[$€]\s?\d+(?:[.,]\d+)*(?:\s*[kmbKMB])?"
            r"|\b\d{1,3}(?:[.,]\d{3})+\b"
            r"|\b\d+(?:[.,]\d+)?\s*(?:x|ms|s|kb|mb|gb|tb|millones|miles|users|usuarios|clientes|registros|rows|records|filas|casos|items|archivos|files|commits|equipos|teams|personas|empresas|días|dias|days|horas|hours|meses|months|años|years)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "date_or_year",
        re.compile(
            r"(?:"
            r"\b(?:19|20)\d{2}\b"
            r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
            r"|\b(?:ene|feb|mar|abr|may|jun|jul|ago|sep|oct|nov|dic|jan|apr|aug|dec)[a-z]*\.?\s+\d{1,2}(?:,?\s+\d{4})?\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "url_or_path",
        re.compile(
            r"(?:"
            r"https?://[^\s)\]>\"']+"
            r"|(?:^|\s)(?:src|app|lib|api|docs|tests)/[A-Za-z0-9_./-]+"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "direct_quote",
        re.compile(r"(?:\"[^\"\n]{12,}\"|«[^»\n]{12,}»|“[^”\n]{12,}”)"),
    ),
    (
        "authority_or_study",
        re.compile(
            r"\b(?:"
            r"según\s+(?:un|una|el|la)\s+(?:estudio|informe|reporte|encuesta|paper|ley|norma|artículo)"
            r"|according\s+to\s+(?:a|an|the)\s+(?:study|report|survey|paper|law|regulation|article)"
            r"|artículo\s+\d+|decreto\s+\d+|ley\s+(?:de|n[°º]?)\s*\w+|ISO\s*\d+"
            r"|Gartner|McKinsey|Forrester|Statista|Harvard|Stanford|MIT|OMS|WHO|ONU|UN"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "absolute_superlative",
        re.compile(
            r"\b(?:"
            r"100\s*%|siempre|nunca|jamás|todos\s+los|todas\s+las|ningún|ninguna|garantizado|comprobado|infalible"
            r"|always|never|guaranteed|proven|every\s+single|zero\s+errors|cero\s+errores|100\s+percent"
            r")\b",
            re.IGNORECASE,
        ),
    ),
]

_SOURCE_EVIDENCE_RE = re.compile(
    r"(?:"
    r"\(\s*(?:fuente|source|ref|vía|via)\s*[:=]\s*[^)]+\)"
    r"|\[\s*(?:fuente|source|ref)\s*[:=]\s*[^\]]+\]"
    r"|\[\^\d+\]"
    r"|\b(?:verificado\s+(?:en|con|contra|por)|verified\s+(?:against|via|in|by)|comprobado\s+(?:en|por)|measured\s+(?:in|on)|observed\s+in|según\s+(?:el\s+archivo|el\s+log|el\s+output|la\s+documentación\s+oficial))\b"
    r")",
    re.IGNORECASE,
)

_INFERENCE_RE = re.compile(
    r"\b(?:"
    r"dado\s+que|por\s+lo\s+tanto|por\s+ende|se\s+deduce|implica\s+que|lo\s+cual\s+sugiere|probablemente|estimado|aproximadamente|aprox\.?"
    r"|given\s+that|therefore|hence|thus|implies\s+that|suggests\s+that|probably|estimated|approximately|circa|likely|might|may\s+indicate"
    r")\b",
    re.IGNORECASE,
)

_PLACEHOLDER_RE = re.compile(r"\[DATO PENDIENTE:[^\]]*\]", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*```")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ\"«“\[0-9])")


@dataclass(frozen=True)
class ClaimFinding:
    line: int
    category: ClaimCategory
    signals: list[str]
    text: str
    suggested_placeholder: str | None = None


@dataclass(frozen=True)
class AuditReport:
    risk_score: int
    risk_level: RiskLevel
    total_claims: int
    counts: dict[ClaimCategory, int]
    visible_placeholders: int
    findings: list[ClaimFinding]

    def to_dict(self) -> dict[str, object]:
        return {
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "total_claims": self.total_claims,
            "counts": dict(self.counts),
            "visible_placeholders": self.visible_placeholders,
            "findings": [asdict(f) for f in self.findings],
        }


def _extract_statements(text: str) -> list[tuple[int, str]]:
    statements: list[tuple[int, str]] = []
    in_fence = False
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if _CODE_FENCE_RE.match(raw_line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        cleaned = raw_line.strip()
        if not cleaned or cleaned.startswith("---"):
            continue
        cleaned = re.sub(r"^(?:#{1,6}\s+|[-*+]\s+|\d+\.\s+|>\s+)", "", cleaned).strip()
        if not cleaned:
            continue
        for chunk in _SENTENCE_SPLIT_RE.split(cleaned):
            stmt = chunk.strip()
            if stmt:
                statements.append((line_no, stmt))
    return statements


def _detect_signals(statement: str) -> list[str]:
    matched: list[str] = []
    for name, pattern in _SIGNAL_PATTERNS:
        if pattern.search(statement):
            matched.append(name)
    return matched


def _classify_statement(statement: str) -> ClaimCategory:
    if _SOURCE_EVIDENCE_RE.search(statement):
        return "HECHO_CON_FUENTE"
    if _INFERENCE_RE.search(statement):
        return "INFERENCIA"
    return "SUPOSICION_SIN_FUENTE"


def _risk_level(score: int) -> RiskLevel:
    if score >= 70:
        return "CRITICAL"
    if score >= 40:
        return "HIGH"
    if score >= 15:
        return "MEDIUM"
    return "LOW"


def audit_text(text: str) -> AuditReport:
    """Audit text offline using deterministic claim & source heuristics."""
    visible_placeholders = len(_PLACEHOLDER_RE.findall(text))
    findings: list[ClaimFinding] = []
    counts: dict[ClaimCategory, int] = {
        "HECHO_CON_FUENTE": 0,
        "INFERENCIA": 0,
        "SUPOSICION_SIN_FUENTE": 0,
    }

    unsourced_weight = 0
    for line_no, stmt in _extract_statements(text):
        # Statements already downgraded with an explicit placeholder are handled transparently.
        stmt_without_placeholder = _PLACEHOLDER_RE.sub("", stmt).strip()
        if not stmt_without_placeholder:
            continue
        signals = _detect_signals(stmt_without_placeholder)
        if not signals:
            continue
        category = _classify_statement(stmt_without_placeholder)
        counts[category] += 1
        placeholder: str | None = None
        if category == "SUPOSICION_SIN_FUENTE":
            unsourced_weight += sum(_SIGNAL_WEIGHTS.get(sig, 10) for sig in signals)
            placeholder = f"[DATO PENDIENTE: verificar {', '.join(signals)} contra fuente primaria]"
        elif category == "INFERENCIA":
            unsourced_weight += 4

        findings.append(
            ClaimFinding(
                line=line_no,
                category=category,
                signals=signals,
                text=stmt,
                suggested_placeholder=placeholder,
            )
        )

    total_claims = len(findings)
    if total_claims == 0:
        score = 0
    else:
        unsourced_ratio = counts["SUPOSICION_SIN_FUENTE"] / total_claims
        raw_score = unsourced_weight + round(unsourced_ratio * 25) - min(10, visible_placeholders * 3)
        score = max(0, min(100, raw_score))

    return AuditReport(
        risk_score=score,
        risk_level=_risk_level(score),
        total_claims=total_claims,
        counts=counts,
        visible_placeholders=visible_placeholders,
        findings=findings,
    )
