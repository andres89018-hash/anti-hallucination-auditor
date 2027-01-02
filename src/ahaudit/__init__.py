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

__version__ = "2.0.0"
__all__ = [
    "AuditReport",
    "ClaimFinding",
    "SourceCorpus",
    "__version__",
    "apply_baseline",
    "audit_text",
    "build_audit_prompt",
    "load_baseline",
    "load_sources",
    "redact_unverified",
    "write_baseline",
]
