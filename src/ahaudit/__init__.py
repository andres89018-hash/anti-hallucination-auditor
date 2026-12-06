"""Deterministic offline & prompt-assisted anti-hallucination auditor."""

from .auditor import AuditReport, ClaimFinding, audit_text
from .prompt import build_audit_prompt

__version__ = "0.1.0"
__all__ = ["AuditReport", "ClaimFinding", "__version__", "audit_text", "build_audit_prompt"]
