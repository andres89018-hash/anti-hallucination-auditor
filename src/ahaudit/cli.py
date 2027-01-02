"""CLI entrypoint for anti-hallucination-auditor (`ahaudit`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .auditor import (
    AuditReport,
    DirectoryAuditReport,
    RuleSet,
    apply_baseline,
    apply_baseline_directory,
    assert_report_invariants,
    audit_directory,
    audit_text,
    format_markdown_report_directory,
    format_markdown_report_single,
    format_sarif_report,
    load_baseline,
    load_rules,
    load_sources,
    redact_unverified,
    write_baseline,
)
from .prompt import build_audit_prompt
from .rag_trace import (
    audit_trace_file,
    format_human_trace,
    format_markdown_trace_report,
    verify_local_markdown_links,
)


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


def _format_human_directory(report: DirectoryAuditReport) -> str:
    lines = [
        f"SCAN-DIR: {report.directory} | files={report.files_scanned} "
        f"| with_findings={report.files_with_findings} "
        f"| max_risk={report.max_risk_score}/100 ({report.risk_level}) "
        f"| avg_risk={report.avg_risk_score}/100 | claims={report.total_claims}",
    ]
    rows: list[str] = []
    for entry in report.files:
        for f in entry.report.findings:
            safe_text = f.text.replace("|", "\\|")
            rows.append(
                f"| {entry.file} | {f.line} | {f.category} | {','.join(f.signals)} | {safe_text} |"
            )
    if not rows:
        lines.append("No high-risk verifiable claims detected.")
        return "\n".join(lines)

    lines.append("")
    lines.append("| File | Line | Category | Signals | Claim |")
    lines.append("|---|---|---|---|---|")
    lines.extend(rows)
    return "\n".join(lines)


def _write_report(report_path: str, content: str) -> None:
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")


def _load_optional_rules(rules_path: str | None) -> RuleSet | None:
    if not rules_path:
        return None
    return load_rules(rules_path)


def _run_trace_jsonl(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="ahaudit trace-jsonl",
        description="Evaluate RAG/agent JSONL traces (grounding coverage, drift, phantom citations).",
    )
    parser.add_argument("traces", help="Path to traces .jsonl")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    parser.add_argument("--report", default=None, metavar="OUT.md", help="Export Markdown report")
    parser.add_argument(
        "--min-grounding",
        type=float,
        default=None,
        metavar="PCT",
        help="Exit 2 if mean_grounding_coverage < PCT (0-100)",
    )
    parser.add_argument(
        "--fail-above",
        type=int,
        default=None,
        metavar="SCORE",
        help="Exit 2 if max_risk_score exceeds SCORE (0-100)",
    )
    args = parser.parse_args(argv)
    try:
        summary = audit_trace_file(args.traces)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.report:
        _write_report(args.report, format_markdown_trace_report(summary))
    print(summary.to_json() if args.json else format_human_trace(summary))
    if args.min_grounding is not None and summary.mean_grounding_coverage < args.min_grounding:
        return 2
    if args.fail_above is not None and summary.max_risk_score > args.fail_above:
        return 2
    return 0


def _links_for_dir(directory: str, exts: list[str]) -> list[dict]:
    out: list[dict] = []
    root = Path(directory)
    want = {e.lower() if e.startswith(".") else "." + e.lower() for e in exts}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in want:
            for b in verify_local_markdown_links(p.read_text(encoding="utf-8"), p.parent):
                out.append({"file": str(p.relative_to(root)), **b})
    return out


def _print_dead_links(dead: list[dict]) -> None:
    print(f"DEAD_LOCAL_REFERENCE: {len(dead)}")
    for d in dead:
        print(f"  {d.get('file', '')}:{d['line']} -> {d['target']}")


def _emit_json(report, dead: list[dict] | None) -> None:
    data = report.to_dict()
    if dead is not None:
        data["dead_local_references"] = dead
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _run_scan_dir(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="ahaudit scan-dir",
        description="Recursively audit all matching files in a directory.",
    )
    parser.add_argument("directory", help="Path to directory to scan")
    parser.add_argument(
        "--ext",
        default=".md,.txt",
        help="Comma-separated file extensions to include (default: .md,.txt)",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    parser.add_argument(
        "--report",
        default=None,
        metavar="OUT.md",
        help="Export clean Markdown findings report to OUT.md",
    )
    parser.add_argument(
        "--rules",
        default=None,
        metavar="RULES.json",
        help="Path to JSON file with custom/disabled risk rules",
    )
    parser.add_argument(
        "--fail-above",
        type=int,
        default=None,
        metavar="SCORE",
        help="Exit with code 2 if max_risk_score exceeds SCORE (0-100)",
    )
    parser.add_argument(
        "--sarif",
        default=None,
        metavar="OUT.sarif",
        help="Export SARIF 2.1.0 report for GitHub Code Scanning",
    )
    parser.add_argument(
        "--strict-source",
        action="store_true",
        help="Exit with code 2 if any SUPOSICION_SIN_FUENTE is detected",
    )
    parser.add_argument(
        "--sources",
        action="append",
        default=None,
        metavar="PATH",
        help="Reference file or directory (.md/.txt/.json) to verify claims against (repeatable)",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        metavar="BASELINE.json",
        help="Filter out findings already recorded in BASELINE.json",
    )
    parser.add_argument(
        "--write-baseline",
        default=None,
        metavar="BASELINE.json",
        help="Write current findings to BASELINE.json for future filtering",
    )
    parser.add_argument(
        "--check-links",
        action="store_true",
        help="Report broken local markdown links (DEAD_LOCAL_REFERENCE)",
    )
    args = parser.parse_args(argv)

    try:
        rules = _load_optional_rules(args.rules)
        sources = load_sources(args.sources) if args.sources else None
        baseline = load_baseline(args.baseline) if args.baseline else None
        exts = [e.strip() for e in args.ext.split(",") if e.strip()]
        report = audit_directory(args.directory, extensions=exts, rules=rules, sources=sources)
        if args.write_baseline:
            write_baseline(report, args.write_baseline)
        if baseline is not None:
            report = apply_baseline_directory(report, baseline, rules=rules)
        assert_report_invariants(report)
        dead = _links_for_dir(args.directory, exts) if args.check_links else None
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.report:
        _write_report(args.report, format_markdown_report_directory(report))
    if args.sarif:
        sarif_payload = format_sarif_report(report, tool_version=__version__)
        _write_report(args.sarif, json.dumps(sarif_payload, ensure_ascii=False, indent=2) + "\n")

    if args.json:
        _emit_json(report, dead)
    else:
        print(_format_human_directory(report))
        if dead is not None:
            _print_dead_links(dead)

    if args.strict_source and (
        report.counts["SUPOSICION_SIN_FUENTE"] > 0 or report.counts.get("PHANTOM_CITATION", 0) > 0
    ):
        return 2
    if args.fail_above is not None and report.max_risk_score > args.fail_above:
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "scan-dir":
        return _run_scan_dir(raw_argv[1:])
    if raw_argv and raw_argv[0] == "trace-jsonl":
        return _run_trace_jsonl(raw_argv[1:])

    parser = argparse.ArgumentParser(
        prog="ahaudit",
        description="Audit AI-generated text or directories (use `ahaudit scan-dir <dir>`) for unsourced claims.",
    )
    parser.add_argument("file", nargs="?", help="Path to .md or .txt file to audit (or `scan-dir <dir>`)")
    parser.add_argument("--stdin", action="store_true", help="Read input text from stdin")
    parser.add_argument("--json", action="store_true", help="Output structured JSON for agents")
    parser.add_argument(
        "--report",
        default=None,
        metavar="OUT.md",
        help="Export clean Markdown findings report to OUT.md",
    )
    parser.add_argument(
        "--rules",
        default=None,
        metavar="RULES.json",
        help="Path to JSON file with custom/disabled risk rules",
    )
    parser.add_argument(
        "--prompt-only",
        action="store_true",
        help="Print the LLM verification prompt (embeds input if provided)",
    )
    parser.add_argument(
        "--fail-above",
        type=int,
        default=None,
        metavar="SCORE",
        help="Exit with code 2 if risk_score exceeds SCORE (0-100)",
    )
    parser.add_argument(
        "--sarif",
        default=None,
        metavar="OUT.sarif",
        help="Export SARIF 2.1.0 report for GitHub Code Scanning",
    )
    parser.add_argument(
        "--strict-source",
        action="store_true",
        help="Exit with code 2 if any SUPOSICION_SIN_FUENTE is detected",
    )
    parser.add_argument(
        "--sources",
        action="append",
        default=None,
        metavar="PATH",
        help="Reference file or directory (.md/.txt/.json) to verify claims against (repeatable)",
    )
    parser.add_argument(
        "--redact-out",
        default=None,
        metavar="OUT.md",
        help="Write text with high/critical findings wrapped in [NEEDS_VERIFICATION: ...]",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        metavar="BASELINE.json",
        help="Filter out findings already recorded in BASELINE.json",
    )
    parser.add_argument(
        "--write-baseline",
        default=None,
        metavar="BASELINE.json",
        help="Write current findings to BASELINE.json for future filtering",
    )
    parser.add_argument(
        "--check-links",
        action="store_true",
        help="Report broken local markdown links (DEAD_LOCAL_REFERENCE)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    args = parser.parse_args(raw_argv)

    if args.file and args.stdin:
        parser.error("Cannot combine positional <file> with --stdin.")

    text: str | None = None
    file_label = "stdin"
    if args.stdin:
        text = sys.stdin.read()
    elif args.file:
        path = Path(args.file)
        if not path.is_file():
            print(f"error: file not found: {args.file}", file=sys.stderr)
            return 1
        file_label = path.name
        text = path.read_text(encoding="utf-8")
    elif not args.prompt_only:
        parser.error("Provide <file>, --stdin, --prompt-only, or `scan-dir <dir>`.")

    if args.prompt_only:
        print(build_audit_prompt(text))
        return 0

    try:
        rules = _load_optional_rules(args.rules)
        sources = load_sources(args.sources) if args.sources else None
        baseline = load_baseline(args.baseline) if args.baseline else None
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    assert text is not None
    report = audit_text(text, rules=rules, sources=sources)
    if args.write_baseline:
        write_baseline(report, args.write_baseline)
    if baseline is not None:
        report = apply_baseline(report, baseline, rules=rules)
    assert_report_invariants(report)

    if args.report:
        _write_report(args.report, format_markdown_report_single(report, file_label=file_label))
    if args.sarif:
        sarif_payload = format_sarif_report(report, file_label=file_label, tool_version=__version__)
        _write_report(args.sarif, json.dumps(sarif_payload, ensure_ascii=False, indent=2) + "\n")
    if args.redact_out:
        _write_report(args.redact_out, redact_unverified(text, report))

    dead: list[dict] | None = None
    if args.check_links:
        base = Path(args.file).parent if args.file else Path.cwd()
        dead = verify_local_markdown_links(text, base)
    if args.json:
        _emit_json(report, dead)
    else:
        print(_format_human(report))
        if dead is not None:
            _print_dead_links(dead)

    if args.strict_source and (
        report.counts["SUPOSICION_SIN_FUENTE"] > 0 or report.counts.get("PHANTOM_CITATION", 0) > 0
    ):
        return 2
    if args.fail_above is not None and report.risk_score > args.fail_above:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
