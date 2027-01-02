"""Deterministic offline claim extractor, directory scanner, and hallucination-risk classifier."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal

ClaimCategory = Literal["HECHO_CON_FUENTE", "INFERENCIA", "SUPOSICION_SIN_FUENTE", "PHANTOM_CITATION"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
SeverityLevel = Literal["low", "medium", "high", "critical"]

_SOURCE_EXTENSIONS: set[str] = {".md", ".txt", ".json"}
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_FILE_REF_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\['\"`]))"
    r"(?:(?:src|app|lib|api|docs|tests|output|data|reports)/[A-Za-z0-9_./-]+"
    r"|[A-Za-z0-9_.-]+\.(?:md|txt|json|csv|ya?ml|py|pdf|log))\b",
    re.IGNORECASE,
)
_NUMERIC_TOKEN_RE = re.compile(
    r"(?:"
    r"\b\d+(?:[.,]\d+)?%"
    r"|[$€]\s?\d+(?:[.,]\d+)*(?:\s*[kmbKMB])?"
    r"|\b\d{1,3}(?:[.,]\d{3})+\b"
    r"|\b\d+(?:[.,]\d+)?\s*(?:x|ms|s|kb|mb|gb|tb|millones|miles|users|usuarios|clientes|registros|rows|records|filas|casos|items|archivos|files|commits|equipos|teams|personas|empresas|días|dias|days|horas|hours|meses|months|años|years)\b"
    r")",
    re.IGNORECASE,
)
_PLAIN_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")

_SKIP_DIRS: set[str] = {".git", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache"}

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
class RuleSet:
    """Configurable signal patterns, weights, and source-evidence patterns."""

    signal_patterns: list[tuple[str, re.Pattern[str]]]
    signal_weights: dict[str, int]
    source_patterns: list[re.Pattern[str]]


def default_rules() -> RuleSet:
    return RuleSet(
        signal_patterns=list(_SIGNAL_PATTERNS),
        signal_weights=dict(_SIGNAL_WEIGHTS),
        source_patterns=[_SOURCE_EVIDENCE_RE],
    )


def load_rules(path: str | Path) -> RuleSet:
    """Load custom rules JSON file and merge with built-in defaults.

    Supported JSON keys:
      - signals: [{"name": str, "pattern": str, "weight": int (optional, default 15)}]
      - disable_signals: [str, ...]
      - source_patterns: [str, ...]
    """
    rule_path = Path(path)
    if not rule_path.is_file():
        raise FileNotFoundError(f"rules file not found: {path}")

    try:
        raw = json.loads(rule_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in rules file {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError("rules JSON root must be an object")

    disabled = set(raw.get("disable_signals", []))
    if not all(isinstance(x, str) for x in disabled):
        raise ValueError("'disable_signals' must be a list of strings")

    patterns: list[tuple[str, re.Pattern[str]]] = [
        (name, pat) for name, pat in _SIGNAL_PATTERNS if name not in disabled
    ]
    weights: dict[str, int] = {k: v for k, v in _SIGNAL_WEIGHTS.items() if k not in disabled}

    custom_signals = raw.get("signals", [])
    if not isinstance(custom_signals, list):
        raise ValueError("'signals' must be a list of objects")

    for entry in custom_signals:
        if not isinstance(entry, dict) or "name" not in entry or "pattern" not in entry:
            raise ValueError("each signal rule requires 'name' and 'pattern'")
        name = str(entry["name"]).strip()
        pattern_str = str(entry["pattern"])
        weight = int(entry.get("weight", 15))
        if not name:
            raise ValueError("signal 'name' cannot be empty")
        try:
            compiled = re.compile(pattern_str, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"invalid regex for signal '{name}': {exc}") from exc
        patterns = [(n, p) for n, p in patterns if n != name]
        patterns.append((name, compiled))
        weights[name] = max(1, min(100, weight))

    source_patterns: list[re.Pattern[str]] = [_SOURCE_EVIDENCE_RE]
    extra_sources = raw.get("source_patterns", [])
    if not isinstance(extra_sources, list):
        raise ValueError("'source_patterns' must be a list of regex strings")
    for src_pat in extra_sources:
        try:
            source_patterns.append(re.compile(str(src_pat), re.IGNORECASE))
        except re.error as exc:
            raise ValueError(f"invalid regex in 'source_patterns': {exc}") from exc

    return RuleSet(
        signal_patterns=patterns,
        signal_weights=weights,
        source_patterns=source_patterns,
    )


@dataclass(frozen=True)
class SourceCorpus:
    """Extracted verifiable facts (numbers, URLs, file identifiers) from reference sources."""

    numbers: frozenset[str]
    urls: frozenset[str]
    identifiers: frozenset[str]
    files_loaded: int = 0


def _normalize_number_variants(token: str) -> set[str]:
    cleaned = re.sub(r"\s+", " ", token.strip().lower())
    variants = {cleaned}
    compact = re.sub(r"[\s,$€]", "", cleaned)
    if compact:
        variants.add(compact)
    core = re.sub(r"[^0-9.]", "", cleaned.replace(",", ""))
    if core:
        variants.add(core)
    return variants


def _normalize_url(url: str) -> str:
    return url.strip().rstrip(".,;:!?)'\"").lower()


def _normalize_identifier(ref: str) -> str:
    return ref.strip().strip("`'\"").replace("\\", "/").lstrip("./").lower()


def load_sources(paths: Iterable[str | Path]) -> SourceCorpus:
    """Load reference corpus from one or more files or directories (.md, .txt, .json)."""
    numbers: set[str] = set()
    urls: set[str] = set()
    identifiers: set[str] = set()
    files_loaded = 0

    source_files: list[tuple[Path, Path | None]] = []
    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            raise FileNotFoundError(f"source path not found: {raw_path}")
        if p.is_file():
            source_files.append((p, None))
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in _SKIP_DIRS for part in child.relative_to(p).parts):
                    continue
                if child.is_file() and child.suffix.lower() in _SOURCE_EXTENSIONS:
                    source_files.append((child, p))

    for fpath, root in source_files:
        text = fpath.read_text(encoding="utf-8", errors="replace")
        files_loaded += 1
        identifiers.add(_normalize_identifier(fpath.name))
        identifiers.add(_normalize_identifier(fpath.as_posix()))
        if root is not None:
            identifiers.add(_normalize_identifier(fpath.relative_to(root).as_posix()))

        for m in _NUMERIC_TOKEN_RE.findall(text):
            numbers.update(_normalize_number_variants(m))
        for m in _PLAIN_NUMBER_RE.findall(text):
            numbers.update(_normalize_number_variants(m))
        for u in _URL_RE.findall(text):
            urls.add(_normalize_url(u))
        for ref in _FILE_REF_RE.findall(text):
            norm_ref = _normalize_identifier(ref)
            identifiers.add(norm_ref)
            identifiers.add(Path(norm_ref).name)

    return SourceCorpus(
        numbers=frozenset(numbers),
        urls=frozenset(urls),
        identifiers=frozenset(identifiers),
        files_loaded=files_loaded,
    )


def _is_metric_grounded(statement: str, sources: SourceCorpus) -> bool:
    matches = _NUMERIC_TOKEN_RE.findall(statement)
    if not matches:
        return False
    for tok in matches:
        variants = _normalize_number_variants(tok)
        if not (variants & sources.numbers):
            return False
    return True


def _find_phantom_citations(statement: str, sources: SourceCorpus) -> tuple[list[str], SeverityLevel]:
    missing_urls: list[str] = []
    for raw_url in _URL_RE.findall(statement):
        norm = _normalize_url(raw_url)
        if norm not in sources.urls:
            missing_urls.append(raw_url.rstrip(".,;:!?)'\""))

    missing_refs: list[str] = []
    for raw_ref in _FILE_REF_RE.findall(statement):
        norm = _normalize_identifier(raw_ref)
        base = Path(norm).name
        if norm not in sources.identifiers and base not in sources.identifiers:
            missing_refs.append(raw_ref)

    if missing_urls:
        return missing_urls + missing_refs, "critical"
    if missing_refs:
        return missing_refs, "high"
    return [], "low"


@dataclass(frozen=True)
class ClaimFinding:
    line: int
    category: ClaimCategory
    signals: list[str]
    text: str
    suggested_placeholder: str | None = None
    severity: SeverityLevel = "medium"
    rule_id: str = ""


@dataclass(frozen=True)
class AuditReport:
    risk_score: int
    risk_level: RiskLevel
    total_claims: int
    counts: dict[ClaimCategory, int]
    visible_placeholders: int
    findings: list[ClaimFinding]
    grounded_claims_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "total_claims": self.total_claims,
            "counts": dict(self.counts),
            "visible_placeholders": self.visible_placeholders,
            "grounded_claims_count": self.grounded_claims_count,
            "findings": [asdict(f) for f in self.findings],
        }


@dataclass(frozen=True)
class FileAuditEntry:
    file: str
    report: AuditReport

    def to_dict(self) -> dict[str, object]:
        data = self.report.to_dict()
        data["file"] = self.file
        return data


@dataclass(frozen=True)
class DirectoryAuditReport:
    directory: str
    extensions: list[str]
    files_scanned: int
    files_with_findings: int
    max_risk_score: int
    avg_risk_score: int
    risk_level: RiskLevel
    total_claims: int
    counts: dict[ClaimCategory, int]
    files: list[FileAuditEntry]
    grounded_claims_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "directory": self.directory,
            "extensions": list(self.extensions),
            "files_scanned": self.files_scanned,
            "files_with_findings": self.files_with_findings,
            "max_risk_score": self.max_risk_score,
            "avg_risk_score": self.avg_risk_score,
            "risk_level": self.risk_level,
            "total_claims": self.total_claims,
            "counts": dict(self.counts),
            "grounded_claims_count": self.grounded_claims_count,
            "files": [f.to_dict() for f in self.files],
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


def _detect_signals(statement: str, rules: RuleSet) -> list[str]:
    matched: list[str] = []
    for name, pattern in rules.signal_patterns:
        if pattern.search(statement):
            matched.append(name)
    return matched


def _classify_statement(statement: str, rules: RuleSet) -> ClaimCategory:
    if any(pat.search(statement) for pat in rules.source_patterns):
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


def _finding_severity(category: ClaimCategory, signals: list[str], rules: RuleSet) -> SeverityLevel:
    if category == "PHANTOM_CITATION":
        return "critical"
    if category == "HECHO_CON_FUENTE":
        return "low"
    if category == "INFERENCIA":
        return "medium"
    weight = sum(rules.signal_weights.get(sig, 10) for sig in signals)
    if weight >= 30:
        return "critical"
    if weight >= 12:
        return "high"
    return "medium"


def _compute_report_from_findings(
    findings: list[ClaimFinding],
    visible_placeholders: int,
    rules: RuleSet,
    grounded_claims_count: int = 0,
) -> AuditReport:
    counts: dict[ClaimCategory, int] = {
        "HECHO_CON_FUENTE": 0,
        "INFERENCIA": 0,
        "SUPOSICION_SIN_FUENTE": 0,
        "PHANTOM_CITATION": 0,
    }
    unsourced_weight = 0
    for f in findings:
        counts[f.category] += 1
        if f.category == "PHANTOM_CITATION":
            unsourced_weight += 30
        elif f.category == "SUPOSICION_SIN_FUENTE":
            unsourced_weight += sum(rules.signal_weights.get(sig, 10) for sig in f.signals)
        elif f.category == "INFERENCIA":
            unsourced_weight += 4

    total_claims = len(findings)
    if total_claims == 0:
        score = 0
    else:
        unsourced_like = counts["SUPOSICION_SIN_FUENTE"] + counts["PHANTOM_CITATION"]
        unsourced_ratio = unsourced_like / total_claims
        raw_score = unsourced_weight + round(unsourced_ratio * 25) - min(10, visible_placeholders * 3)
        score = max(0, min(100, raw_score))

    return AuditReport(
        risk_score=score,
        risk_level=_risk_level(score),
        total_claims=total_claims,
        counts=counts,
        visible_placeholders=visible_placeholders,
        findings=findings,
        grounded_claims_count=grounded_claims_count,
    )


def audit_text(
    text: str,
    rules: RuleSet | None = None,
    sources: SourceCorpus | None = None,
) -> AuditReport:
    """Audit text offline using deterministic claim & source heuristics."""
    active_rules = rules if rules is not None else default_rules()
    visible_placeholders = len(_PLACEHOLDER_RE.findall(text))
    findings: list[ClaimFinding] = []
    grounded_claims_count = 0

    for line_no, stmt in _extract_statements(text):
        stmt_without_placeholder = _PLACEHOLDER_RE.sub("", stmt).strip()
        if not stmt_without_placeholder:
            continue

        if sources is not None:
            missing_refs, phantom_severity = _find_phantom_citations(stmt_without_placeholder, sources)
            if missing_refs:
                findings.append(
                    ClaimFinding(
                        line=line_no,
                        category="PHANTOM_CITATION",
                        signals=["phantom_citation"],
                        text=stmt,
                        suggested_placeholder=(
                            f"[DATO PENDIENTE: verificar cita ausente en corpus ({', '.join(missing_refs)})]"
                        ),
                        severity=phantom_severity,
                        rule_id="PHANTOM_CITATION",
                    )
                )

        signals = _detect_signals(stmt_without_placeholder, active_rules)
        if not signals:
            continue

        if sources is not None and "numeric_metric" in signals:
            if _is_metric_grounded(stmt_without_placeholder, sources):
                grounded_claims_count += 1
                signals = [s for s in signals if s != "numeric_metric"]
                if not signals:
                    continue

        category = _classify_statement(stmt_without_placeholder, active_rules)
        placeholder: str | None = None
        if category == "SUPOSICION_SIN_FUENTE":
            placeholder = f"[DATO PENDIENTE: verificar {', '.join(signals)} contra fuente primaria]"

        findings.append(
            ClaimFinding(
                line=line_no,
                category=category,
                signals=signals,
                text=stmt,
                suggested_placeholder=placeholder,
                severity=_finding_severity(category, signals, active_rules),
                rule_id=category,
            )
        )

    return _compute_report_from_findings(
        findings=findings,
        visible_placeholders=visible_placeholders,
        rules=active_rules,
        grounded_claims_count=grounded_claims_count,
    )


def redact_unverified(text: str, result: AuditReport) -> str:
    """Wrap fragments with high/critical findings in [NEEDS_VERIFICATION: ...]."""
    by_line: dict[int, list[str]] = {}
    for f in result.findings:
        if f.severity in {"high", "critical"}:
            by_line.setdefault(f.line, []).append(f.text)
    if not by_line:
        return text

    out_lines: list[str] = []
    for line_no, raw_line in enumerate(text.splitlines(keepends=True), start=1):
        targets = by_line.get(line_no)
        if not targets:
            out_lines.append(raw_line)
            continue
        updated = raw_line
        seen: set[str] = set()
        for frag in targets:
            if not frag or frag in seen:
                continue
            seen.add(frag)
            wrapped = f"[NEEDS_VERIFICATION: {frag}]"
            if wrapped not in updated and frag in updated:
                updated = updated.replace(frag, wrapped, 1)
        out_lines.append(updated)
    return "".join(out_lines)


def write_baseline(report: AuditReport | DirectoryAuditReport, path: str | Path) -> None:
    """Persist current findings as a baseline JSON keyed by (rule_id, matched_text)."""
    pairs: set[tuple[str, str]] = set()
    if isinstance(report, AuditReport):
        for f in report.findings:
            pairs.add((f.rule_id or f.category, f.text))
    else:
        for entry in report.files:
            for f in entry.report.findings:
                pairs.add((f.rule_id or f.category, f.text))

    payload = {
        "version": "2.0.0",
        "entries": [
            {"rule_id": rule_id, "matched_text": matched_text}
            for rule_id, matched_text in sorted(pairs)
        ],
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_baseline(path: str | Path) -> set[tuple[str, str]]:
    """Load baseline JSON into a set of (rule_id, matched_text) tuples."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"baseline file not found: {path}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in baseline file {path}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
        raise ValueError("baseline JSON must be an object with an 'entries' list")

    result: set[tuple[str, str]] = set()
    for item in raw["entries"]:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("rule_id"), str)
            or not isinstance(item.get("matched_text"), str)
        ):
            raise ValueError("each baseline entry must have string 'rule_id' and 'matched_text'")
        result.add((item["rule_id"], item["matched_text"]))
    return result


def apply_baseline(
    report: AuditReport,
    baseline: set[tuple[str, str]],
    rules: RuleSet | None = None,
) -> AuditReport:
    """Filter out findings present in baseline by (rule_id, matched_text)."""
    active_rules = rules if rules is not None else default_rules()
    filtered = [
        f for f in report.findings if (f.rule_id or f.category, f.text) not in baseline
    ]
    return _compute_report_from_findings(
        findings=filtered,
        visible_placeholders=report.visible_placeholders,
        rules=active_rules,
        grounded_claims_count=report.grounded_claims_count,
    )


def apply_baseline_directory(
    report: DirectoryAuditReport,
    baseline: set[tuple[str, str]],
    rules: RuleSet | None = None,
) -> DirectoryAuditReport:
    """Filter directory report findings against baseline."""
    active_rules = rules if rules is not None else default_rules()
    entries: list[FileAuditEntry] = []
    total_counts: dict[ClaimCategory, int] = {
        "HECHO_CON_FUENTE": 0,
        "INFERENCIA": 0,
        "SUPOSICION_SIN_FUENTE": 0,
        "PHANTOM_CITATION": 0,
    }
    total_claims = 0
    grounded_total = 0
    scores: list[int] = []

    for entry in report.files:
        filtered_rep = apply_baseline(entry.report, baseline, rules=active_rules)
        entries.append(FileAuditEntry(file=entry.file, report=filtered_rep))
        scores.append(filtered_rep.risk_score)
        total_claims += filtered_rep.total_claims
        grounded_total += filtered_rep.grounded_claims_count
        for cat in total_counts:
            total_counts[cat] += filtered_rep.counts[cat]

    max_score = max(scores) if scores else 0
    avg_score = round(sum(scores) / len(scores)) if scores else 0
    files_with_findings = sum(1 for e in entries if e.report.total_claims > 0)

    return DirectoryAuditReport(
        directory=report.directory,
        extensions=list(report.extensions),
        files_scanned=len(entries),
        files_with_findings=files_with_findings,
        max_risk_score=max_score,
        avg_risk_score=avg_score,
        risk_level=_risk_level(max_score),
        total_claims=total_claims,
        counts=total_counts,
        files=entries,
        grounded_claims_count=grounded_total,
    )


def _normalize_extensions(extensions: Iterable[str]) -> list[str]:
    result: list[str] = []
    for ext in extensions:
        cleaned = ext.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = "." + cleaned
        if cleaned not in result:
            result.append(cleaned)
    return result or [".md", ".txt"]


def audit_directory(
    directory: str | Path,
    extensions: Iterable[str] = (".md", ".txt"),
    rules: RuleSet | None = None,
    sources: SourceCorpus | None = None,
) -> DirectoryAuditReport:
    """Recursively audit all matching files in a directory."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"directory not found: {directory}")
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {directory}")

    norm_exts = _normalize_extensions(extensions)
    active_rules = rules if rules is not None else default_rules()

    matched_files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if any(part in _SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.is_file() and path.suffix.lower() in norm_exts:
            matched_files.append(path)

    entries: list[FileAuditEntry] = []
    total_counts: dict[ClaimCategory, int] = {
        "HECHO_CON_FUENTE": 0,
        "INFERENCIA": 0,
        "SUPOSICION_SIN_FUENTE": 0,
        "PHANTOM_CITATION": 0,
    }
    total_claims = 0
    grounded_total = 0
    scores: list[int] = []

    for fpath in matched_files:
        text = fpath.read_text(encoding="utf-8", errors="replace")
        rep = audit_text(text, rules=active_rules, sources=sources)
        rel = fpath.relative_to(root).as_posix()
        entries.append(FileAuditEntry(file=rel, report=rep))
        scores.append(rep.risk_score)
        total_claims += rep.total_claims
        grounded_total += rep.grounded_claims_count
        for cat in total_counts:
            total_counts[cat] += rep.counts[cat]

    max_score = max(scores) if scores else 0
    avg_score = round(sum(scores) / len(scores)) if scores else 0
    files_with_findings = sum(1 for e in entries if e.report.total_claims > 0)

    return DirectoryAuditReport(
        directory=root.as_posix(),
        extensions=norm_exts,
        files_scanned=len(entries),
        files_with_findings=files_with_findings,
        max_risk_score=max_score,
        avg_risk_score=avg_score,
        risk_level=_risk_level(max_score),
        total_claims=total_claims,
        counts=total_counts,
        files=entries,
        grounded_claims_count=grounded_total,
    )


def format_markdown_report_single(report: AuditReport, file_label: str = "stdin") -> str:
    """Export a single-file AuditReport as a clean Markdown document."""
    lines = [
        f"# Anti-Hallucination Audit Report: `{file_label}`",
        "",
        f"- **Risk Score:** `{report.risk_score}/100` (`{report.risk_level}`)",
        f"- **Total Claims:** {report.total_claims}",
        f"- **HECHO_CON_FUENTE:** {report.counts['HECHO_CON_FUENTE']}",
        f"- **INFERENCIA:** {report.counts['INFERENCIA']}",
        f"- **SUPOSICION_SIN_FUENTE:** {report.counts['SUPOSICION_SIN_FUENTE']}",
        f"- **Placeholders visibles:** {report.visible_placeholders}",
        "",
    ]
    if not report.findings:
        lines.append("No high-risk verifiable claims detected.")
        return "\n".join(lines) + "\n"

    lines.extend([
        "## Findings",
        "",
        "| File | Line | Category | Signals | Claim |",
        "|---|---:|---|---|---|",
    ])
    for f in report.findings:
        safe_text = f.text.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{file_label}` | {f.line} | `{f.category}` | `{','.join(f.signals)}` | {safe_text} |")
    return "\n".join(lines) + "\n"


def format_markdown_report_directory(report: DirectoryAuditReport) -> str:
    """Export a DirectoryAuditReport as a clean Markdown document with file+line findings table."""
    lines = [
        f"# Anti-Hallucination Batch Audit Report: `{report.directory}`",
        "",
        f"- **Files Scanned:** {report.files_scanned} (with findings: {report.files_with_findings})",
        f"- **Extensions:** `{', '.join(report.extensions)}`",
        f"- **Max Risk Score:** `{report.max_risk_score}/100` (`{report.risk_level}`) | **Avg Risk Score:** `{report.avg_risk_score}/100`",
        f"- **Total Claims:** {report.total_claims} (`HECHO_CON_FUENTE={report.counts['HECHO_CON_FUENTE']}`, `INFERENCIA={report.counts['INFERENCIA']}`, `SUPOSICION_SIN_FUENTE={report.counts['SUPOSICION_SIN_FUENTE']}`)",
        "",
    ]

    all_rows: list[str] = []
    for entry in report.files:
        for f in entry.report.findings:
            safe_text = f.text.replace("|", "\\|").replace("\n", " ")
            all_rows.append(
                f"| `{entry.file}` | {f.line} | `{f.category}` | `{','.join(f.signals)}` | {safe_text} |"
            )

    if not all_rows:
        lines.append("No high-risk verifiable claims detected across scanned files.")
        return "\n".join(lines) + "\n"

    lines.extend([
        "## Findings by File & Line",
        "",
        "| File | Line | Category | Signals | Claim |",
        "|---|---:|---|---|---|",
        *all_rows,
    ])
    return "\n".join(lines) + "\n"


def assert_report_invariants(report: AuditReport | DirectoryAuditReport) -> None:
    """Verify deterministic requires/ensures invariants on an audit report."""
    if isinstance(report, AuditReport):
        if not (0 <= report.risk_score <= 100):
            raise AssertionError(f"risk_score out of bounds: {report.risk_score}")
        if sum(report.counts.values()) != report.total_claims:
            raise AssertionError("sum(counts.values()) must equal total_claims")
        if len(report.findings) != report.total_claims:
            raise AssertionError("len(findings) must equal total_claims")
    else:
        if not (0 <= report.max_risk_score <= 100) or not (0 <= report.avg_risk_score <= 100):
            raise AssertionError("directory risk scores out of bounds")
        if sum(report.counts.values()) != report.total_claims:
            raise AssertionError("directory sum(counts.values()) must equal total_claims")
        for entry in report.files:
            assert_report_invariants(entry.report)


_SARIF_LEVEL_MAP: dict[ClaimCategory, str] = {
    "PHANTOM_CITATION": "error",
    "SUPOSICION_SIN_FUENTE": "error",
    "INFERENCIA": "warning",
    "HECHO_CON_FUENTE": "note",
}


def format_sarif_report(
    report: AuditReport | DirectoryAuditReport,
    file_label: str = "stdin",
    tool_version: str = "0.2.0",
) -> dict[str, object]:
    """Export an AuditReport or DirectoryAuditReport as SARIF 2.1.0 for GitHub Code Scanning."""
    assert_report_invariants(report)
    results: list[dict[str, object]] = []

    def _emit_findings(uri: str, findings: list[ClaimFinding]) -> None:
        for f in findings:
            results.append(
                {
                    "ruleId": f.category,
                    "level": _SARIF_LEVEL_MAP[f.category],
                    "message": {
                        "text": f"[{', '.join(f.signals)}] {f.text}"
                        + (f" -> {f.suggested_placeholder}" if f.suggested_placeholder else "")
                    },
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": uri},
                                "region": {"startLine": max(1, f.line)},
                            }
                        }
                    ],
                }
            )

    if isinstance(report, AuditReport):
        _emit_findings(file_label, report.findings)
    else:
        for entry in report.files:
            _emit_findings(entry.file, entry.report.findings)

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "anti-hallucination-auditor",
                        "version": tool_version,
                        "informationUri": "https://github.com/andres89018-hash/anti-hallucination-auditor",
                        "rules": [
                            {
                                "id": "PHANTOM_CITATION",
                                "shortDescription": {"text": "Cited URL or file reference absent from source corpus"},
                            },
                            {
                                "id": "SUPOSICION_SIN_FUENTE",
                                "shortDescription": {"text": "Verifiable claim without primary source evidence"},
                            },
                            {
                                "id": "INFERENCIA",
                                "shortDescription": {"text": "Inference or estimate requiring verification"},
                            },
                            {
                                "id": "HECHO_CON_FUENTE",
                                "shortDescription": {"text": "Claim accompanied by source citation"},
                            },
                        ],
                    }
                },
                "results": results,
            }
        ],
    }
