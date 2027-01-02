"""RAG / agent trace evaluation (grounding coverage, numeric drift, phantom citations). Stdlib only."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_NUM_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?%?")
_CITE_NUM_RE = re.compile(r"\[(\d{1,3})\]")
_CITE_AUTHOR_RE = re.compile(r"\(([A-Z][A-Za-z\-]+(?: et al\.)?(?:,? (?:&|and) [A-Z][A-Za-z\-]+)?),? ((?:19|20)\d{2})\)")
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9]{2,}(?:\s+[A-Z][a-zA-Z0-9]{2,})*\b")
_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _norm_num(tok: str) -> str:
    t = tok.replace(",", "")
    pct = t.endswith("%")
    t = t.rstrip("%")
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return t + ("%" if pct else "")


def _numbers(text: str) -> set[str]:
    return {_norm_num(m.group(0)) for m in _NUM_RE.finditer(text)}


def _strip_citations(text: str) -> str:
    text = _CITE_NUM_RE.sub(" ", text)
    text = _CITE_AUTHOR_RE.sub(" ", text)
    return _URL_RE.sub(" ", text)


def _entities(text: str) -> set[str]:
    out: set[str] = set()
    for sent in re.split(r"(?<=[.!?])\s+", text):
        words = sent.split(" ", 1)
        body = words[1] if len(words) > 1 else ""  # skip sentence-initial capital
        for m in _ENTITY_RE.finditer(body):
            out.add(m.group(0).lower())
    return out


@dataclass
class TraceResult:
    id: str
    line: int
    grounding_coverage: float
    risk_score: int
    claims_total: int
    claims_grounded: int
    findings: list[dict[str, str]] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return bool(self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "line": self.line,
            "grounding_coverage": self.grounding_coverage,
            "risk_score": self.risk_score,
            "claims_total": self.claims_total,
            "claims_grounded": self.claims_grounded,
            "flagged": self.flagged,
            "findings": list(self.findings),
        }


@dataclass
class TraceAuditSummary:
    total_traces: int
    flagged_traces: int
    mean_grounding_coverage: float
    min_grounding_coverage: float
    max_risk_score: int
    traces: list[TraceResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_traces": self.total_traces,
            "flagged_traces": self.flagged_traces,
            "mean_grounding_coverage": self.mean_grounding_coverage,
            "min_grounding_coverage": self.min_grounding_coverage,
            "max_risk_score": self.max_risk_score,
            "traces": [t.to_dict() for t in self.traces],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


def evaluate_trace(record: dict[str, Any], line: int = 0) -> TraceResult:
    if not isinstance(record, dict):
        raise ValueError(f"line {line}: trace must be a JSON object")
    answer = record.get("answer")
    context = record.get("context", "")
    if not isinstance(answer, str):
        raise ValueError(f"line {line}: 'answer' must be a string")
    if isinstance(context, list):
        if not all(isinstance(c, str) for c in context):
            raise ValueError(f"line {line}: 'context' list must contain strings")
        context = "\n".join(context)
    if not isinstance(context, str):
        raise ValueError(f"line {line}: 'context' must be a string or list of strings")
    tid = str(record.get("id") or f"trace-{line}")
    ctx_low = context.lower()

    findings: list[dict[str, str]] = []
    body = _strip_citations(answer)

    ans_nums = _numbers(body)
    ctx_nums = _numbers(context)
    missing_nums = sorted(n for n in ans_nums if n not in ctx_nums)
    for n in missing_nums:
        findings.append({"category": "NUMERICAL_DRIFT", "detail": f"{n} not found in context"})

    ans_ents = _entities(body)
    ents_ok = {e for e in ans_ents if e in ctx_low}

    cites: list[str] = []
    for m in _CITE_NUM_RE.finditer(answer):
        cites.append(m.group(0))
    for m in _CITE_AUTHOR_RE.finditer(answer):
        cites.append(m.group(0))
    for m in _URL_RE.finditer(answer):
        cites.append(m.group(0).rstrip(".,;"))
    phantom = 0
    for c in dict.fromkeys(cites):
        if c.lower() not in ctx_low:
            phantom += 1
            findings.append({"category": "PHANTOM_CITATION", "detail": f"{c} not present in context"})

    total = len(ans_nums) + len(ans_ents)
    grounded = (len(ans_nums) - len(missing_nums)) + len(ents_ok)
    coverage = 100.0 if total == 0 else round(100.0 * grounded / total, 2)

    risk = min(100, 25 * len(missing_nums) + 30 * phantom + int(round((100.0 - coverage) * 0.4)))
    return TraceResult(tid, line, coverage, risk, total, grounded, findings)


def audit_traces(records: list[tuple[int, dict[str, Any]]]) -> TraceAuditSummary:
    results = [evaluate_trace(r, ln) for ln, r in records]
    n = len(results)
    if n == 0:
        return TraceAuditSummary(0, 0, 100.0, 100.0, 0, [])
    covs = [r.grounding_coverage for r in results]
    return TraceAuditSummary(
        total_traces=n,
        flagged_traces=sum(1 for r in results if r.flagged),
        mean_grounding_coverage=round(sum(covs) / n, 2),
        min_grounding_coverage=min(covs),
        max_risk_score=max(r.risk_score for r in results),
        traces=results,
    )


def audit_trace_file(path: str | Path) -> TraceAuditSummary:
    records: list[tuple[int, dict[str, Any]]] = []
    with open(path, encoding="utf-8") as fh:
        for ln, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                records.append((ln, json.loads(raw)))
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {ln}: invalid JSON ({exc.msg})") from exc
    return audit_traces(records)


def format_markdown_trace_report(summary: TraceAuditSummary) -> str:
    lines = [
        "# RAG Trace Audit Report",
        "",
        f"- Total traces: {summary.total_traces}",
        f"- Flagged traces: {summary.flagged_traces}",
        f"- Mean grounding coverage: {summary.mean_grounding_coverage}%",
        f"- Min grounding coverage: {summary.min_grounding_coverage}%",
        f"- Max risk score: {summary.max_risk_score}/100",
        "",
        "| Trace | Line | Grounding % | Risk | Findings |",
        "|---|---|---|---|---|",
    ]
    for t in summary.traces:
        fs = "; ".join(f"{f['category']}: {f['detail']}" for f in t.findings).replace("|", "\\|") or "-"
        lines.append(f"| {t.id} | {t.line} | {t.grounding_coverage} | {t.risk_score} | {fs} |")
    return "\n".join(lines) + "\n"


def format_human_trace(summary: TraceAuditSummary) -> str:
    lines = [
        f"TRACE-JSONL: traces={summary.total_traces} | flagged={summary.flagged_traces} "
        f"| mean_grounding={summary.mean_grounding_coverage}% | min_grounding={summary.min_grounding_coverage}% "
        f"| max_risk={summary.max_risk_score}/100"
    ]
    for t in summary.traces:
        for f in t.findings:
            lines.append(f"  [{t.id}] {f['category']}: {f['detail']}")
    return "\n".join(lines)


def verify_local_markdown_links(markdown_text: str, base_dir: Path) -> list[dict]:
    """Return broken local relative links as dicts (line, target, category)."""
    base = Path(base_dir)
    broken: list[dict] = []
    in_fence = False
    for ln, text in enumerate(markdown_text.splitlines(), 1):
        if text.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in _LINK_RE.finditer(text):
            target = m.group(1).strip("<>")
            low = target.lower()
            if not target or target.startswith("#") or re.match(r"^[a-z][a-z0-9+.\-]*:", low):
                continue
            rel = target.split("#", 1)[0].split("?", 1)[0]
            if not rel:
                continue
            if not (base / rel).exists():
                broken.append({"line": ln, "target": target, "category": "DEAD_LOCAL_REFERENCE"})
    return broken
