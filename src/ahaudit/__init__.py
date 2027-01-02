"""Deterministic offline & prompt-assisted anti-hallucination auditor."""

from .auditor import (
    AuditReport,
    ClaimFinding,
    SourceCorpus,
    apply_baseline,
    audit_text,
    load_baseline,
    load_sources,
    redact_unverified,
    write_baseline,
)
from .prompt import build_audit_prompt
from .rag_trace import TraceAuditSummary, audit_trace_file, verify_local_markdown_links

__version__ = "2.2.0"
__all__ = [
    "AuditReport",
    "ClaimFinding",
    "TraceAuditSummary",
    "SourceCorpus",
    "__version__",
    "apply_baseline",
    "audit_text",
    "audit_trace_file",
    "build_audit_prompt",
    "load_baseline",
    "load_sources",
    "redact_unverified",
    "verify_local_markdown_links",
    "write_baseline",
]
