"""CLI entrypoint for anti-hallucination-auditor (`ahaudit`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .auditor import AuditReport, audit_text
from .prompt import build_audit_prompt


def _format_human(report: AuditReport) -> str:
    lines = [
        f"RISK: {report.risk_score}/100 ({report.risk_level}) | claims={report.total_claims} "
        f"| HECHO_CON_FUENTE={report.counts['HECHO_CON_FUENTE']} "
        f"| INFERENCIA={report.counts['INFERENCIA']} "
        f"| SUPOSICION_SIN_FUENTE={report.counts['SUPOSICION_SIN_FUENTE']} "
        f"| placeholders={report.visible_placeholders}",
    ]
    if not report.findings:
        lines.append("No high-risk verifiable claims detected.")
        return "\n".join(lines)

    lines.append("")
    lines.append("| Line | Category | Signals | Claim |")
    lines.append("|---|---|---|---|")
    for f in report.findings:
        safe_text = f.text.replace("|", "\\|")
        lines.append(f"| {f.line} | {f.category} | {','.join(f.signals)} | {safe_text} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ahaudit",
        description="Audit AI-generated text for unsourced claims and hallucination risk.",
    )
    parser.add_argument("file", nargs="?", help="Path to .md or .txt file to audit")
    parser.add_argument("--stdin", action="store_true", help="Read input text from stdin")
    parser.add_argument("--json", action="store_true", help="Output structured JSON for agents")
    parser.add_argument(
        "--prompt-only",
        action="store_true",
        help="Print the PB-004 LLM verification prompt (embeds input if provided)",
    )
    parser.add_argument(
        "--fail-above",
        type=int,
        default=None,
        metavar="SCORE",
        help="Exit with code 2 if risk_score exceeds SCORE (0-100)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    args = parser.parse_args(argv)

    if args.file and args.stdin:
        parser.error("Cannot combine positional <file> with --stdin.")

    text: str | None = None
    if args.stdin:
        text = sys.stdin.read()
    elif args.file:
        path = Path(args.file)
        if not path.is_file():
            print(f"error: file not found: {args.file}", file=sys.stderr)
            return 1
        text = path.read_text(encoding="utf-8")
    elif not args.prompt_only:
        parser.error("Provide <file>, --stdin, or --prompt-only.")

    if args.prompt_only:
        print(build_audit_prompt(text))
        return 0

    assert text is not None
    report = audit_text(text)

    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(_format_human(report))

    if args.fail_above is not None and report.risk_score > args.fail_above:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
