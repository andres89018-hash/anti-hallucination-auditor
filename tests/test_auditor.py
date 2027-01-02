from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ahaudit import __version__
from ahaudit.auditor import (
    apply_baseline,
    assert_report_invariants,
    audit_directory,
    audit_text,
    format_sarif_report,
    load_baseline,
    load_rules,
    load_sources,
    redact_unverified,
    write_baseline,
)
from ahaudit.cli import main
from ahaudit.prompt import build_audit_prompt
from ahaudit.rag_trace import audit_traces, format_markdown_trace_report, verify_local_markdown_links


class AuditorTests(unittest.TestCase):
    def test_flags_unsourced_high_risk_claims(self) -> None:
        sample = (
            "Según un estudio de Gartner en 2025, el 87% de los equipos ahorra $50,000 al año.\n"
            "La API siempre responde en 12ms sin errores en https://example.com/v9/metrics.\n"
            'El CEO dijo literalmente "esta arquitectura reduce costos de forma garantizada".\n'
        )
        report = audit_text(sample)
        self.assertGreaterEqual(report.counts["SUPOSICION_SIN_FUENTE"], 3)
        self.assertEqual(report.counts["HECHO_CON_FUENTE"], 0)
        self.assertGreaterEqual(report.risk_score, 40)
        self.assertIn(report.risk_level, {"HIGH", "CRITICAL"})
        signals = {sig for f in report.findings for sig in f.signals}
        self.assertIn("numeric_metric", signals)
        self.assertIn("date_or_year", signals)
        self.assertIn("url_or_path", signals)
        self.assertIn("authority_or_study", signals)
        self.assertIn("absolute_superlative", signals)
        self.assertIn("direct_quote", signals)

    def test_recognizes_sourced_fact_and_inference(self) -> None:
        sample = (
            "El archivo tiene 67 registros válidos (fuente: conteo directo en output/logs.csv).\n"
            "Dado que 5 filas no tienen correo, probablemente fallará el envío automático.\n"
        )
        report = audit_text(sample)
        self.assertEqual(report.counts["HECHO_CON_FUENTE"], 1)
        self.assertEqual(report.counts["INFERENCIA"], 1)
        self.assertEqual(report.counts["SUPOSICION_SIN_FUENTE"], 0)
        self.assertEqual(report.risk_level, "LOW")

    def test_counts_visible_placeholders_and_skips_code_fences(self) -> None:
        sample = (
            "```python\n"
            "url = 'https://internal.fake/100%'\n"
            "```\n"
            "La tasa base proyectada es 15%.\n"
            "Confirmar tasa actual [DATO PENDIENTE: revisar tabla oficial de 2026].\n"
        )
        report = audit_text(sample)
        self.assertEqual(report.visible_placeholders, 1)
        self.assertEqual(report.total_claims, 1)
        self.assertEqual(report.findings[0].line, 4)

    def test_prompt_only_generator(self) -> None:
        prompt = build_audit_prompt("El 90% de los usuarios prefiere esta función.")
        self.assertIn("HECHO_CON_FUENTE", prompt)
        self.assertIn("SUPOSICION_SIN_FUENTE", prompt)
        self.assertIn("[DATO PENDIENTE:", prompt)
        self.assertIn("El 90% de los usuarios", prompt)

    def test_custom_rules_add_signal_disable_builtin_and_add_source_pattern(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rules_path = Path(tmpdir) / "rules.json"
            rules_path.write_text(
                json.dumps(
                    {
                        "signals": [
                            {"name": "codename_leak", "pattern": r"\bProject\s+Apollo\b", "weight": 30}
                        ],
                        "disable_signals": ["date_or_year"],
                        "source_patterns": [r"\(qa-checked\)"],
                    }
                ),
                encoding="utf-8",
            )
            rules = load_rules(rules_path)
            text = (
                "En 2026 no hubo incidentes.\n"
                "Project Apollo se lanza mañana.\n"
                "El 50% de las pruebas pasó (qa-checked).\n"
            )
            report = audit_text(text, rules=rules)
            # Line 1 (2026) ignored because date_or_year is disabled
            self.assertEqual(report.total_claims, 2)
            self.assertEqual(report.findings[0].signals, ["codename_leak"])
            self.assertEqual(report.findings[0].category, "SUPOSICION_SIN_FUENTE")
            self.assertEqual(report.findings[1].category, "HECHO_CON_FUENTE")

    def test_invalid_rules_json_and_regex_raise_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_json = Path(tmpdir) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_rules(bad_json)

            bad_regex = Path(tmpdir) / "bad_regex.json"
            bad_regex.write_text(
                json.dumps({"signals": [{"name": "broken", "pattern": "[unclosed"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_rules(bad_regex)

    def test_audit_directory_filters_extensions_and_skips_git(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.md").write_text("El 95% de los usuarios aprueba.\n", encoding="utf-8")
            (root / "notes.txt").write_text("Texto limpio sin afirmaciones riesgosas.\n", encoding="utf-8")
            (root / "ignore.py").write_text("rate = '100%'\n", encoding="utf-8")
            git_dir = root / ".git"
            git_dir.mkdir()
            (git_dir / "leak.md").write_text("Según Gartner en 2026 el 99% falla.\n", encoding="utf-8")

            rep = audit_directory(root, extensions=[".md", ".txt"])
            self.assertEqual(rep.files_scanned, 2)
            self.assertEqual(rep.files_with_findings, 1)
            self.assertEqual([f.file for f in rep.files], ["a.md", "notes.txt"])
            self.assertGreater(rep.max_risk_score, 0)

    def test_audit_directory_empty_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rep = audit_directory(tmpdir, extensions=[".md"])
            self.assertEqual(rep.files_scanned, 0)
            self.assertEqual(rep.max_risk_score, 0)
            self.assertEqual(rep.risk_level, "LOW")


class CliTests(unittest.TestCase):
    def test_cli_json_and_fail_above(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            draft = Path(tmpdir) / "draft.md"
            draft.write_text(
                "Según McKinsey en 2026, el 95% de las empresas logra 100% de ROI en https://example.org/roi.\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(draft), "--json", "--fail-above", "20"])
            self.assertEqual(rc, 2)
            payload = json.loads(buf.getvalue())
            self.assertGreater(payload["risk_score"], 20)
            self.assertEqual(payload["counts"]["SUPOSICION_SIN_FUENTE"], 1)

    def test_cli_stdin_and_prompt_only(self) -> None:
        fake_stdin = io.StringIO("En 2025 el 40% falló.\n")
        buf = io.StringIO()
        with patch("sys.stdin", fake_stdin), redirect_stdout(buf):
            rc = main(["--stdin", "--prompt-only"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Base de verificación", out)
        self.assertIn("En 2025 el 40% falló.", out)

    def test_cli_scan_dir_json_and_markdown_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "vault"
            sub = root / "sub"
            sub.mkdir(parents=True)
            (root / "doc1.md").write_text("Línea segura.\nEl 88% de los casos falla.\n", encoding="utf-8")
            (sub / "doc2.txt").write_text("Según Gartner en 2025 siempre funciona.\n", encoding="utf-8")
            out_md = Path(tmpdir) / "reports" / "audit.md"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["scan-dir", str(root), "--ext", ".md,.txt", "--json", "--report", str(out_md)])

            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["files_scanned"], 2)
            self.assertEqual(payload["files_with_findings"], 2)

            self.assertTrue(out_md.is_file())
            md_content = out_md.read_text(encoding="utf-8")
            self.assertIn("| File | Line | Category | Signals | Claim |", md_content)
            self.assertIn("| `doc1.md` | 2 |", md_content)
            self.assertIn("| `sub/doc2.txt` | 1 |", md_content)

    def test_cli_scan_dir_fail_above_returns_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "risky.md").write_text("Según Gartner en 2026 el 100% siempre gana.\n", encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["scan-dir", str(root), "--ext", ".md", "--fail-above", "10"])
            self.assertEqual(rc, 2)
            self.assertIn("SCAN-DIR:", buf.getvalue())

    def test_cli_single_file_with_rules_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            draft = Path(tmpdir) / "draft.md"
            draft.write_text("SecretTokenXYZ aparece aquí.\n", encoding="utf-8")
            rules = Path(tmpdir) / "rules.json"
            rules.write_text(
                json.dumps({"signals": [{"name": "secret_token", "pattern": "SecretTokenXYZ", "weight": 45}]}),
                encoding="utf-8",
            )
            out_md = Path(tmpdir) / "single-report.md"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(draft), "--rules", str(rules), "--report", str(out_md)])
            self.assertEqual(rc, 0)
            self.assertIn("secret_token", buf.getvalue())
            self.assertIn("| `draft.md` | 1 | `SUPOSICION_SIN_FUENTE` | `secret_token` |", out_md.read_text(encoding="utf-8"))

    def test_cli_missing_directory_and_missing_rules_return_1(self) -> None:
        err1 = io.StringIO()
        with redirect_stderr(err1):
            rc1 = main(["scan-dir", "carpeta-inexistente-xyz"])
        self.assertEqual(rc1, 1)
        self.assertIn("error:", err1.getvalue())

        with tempfile.TemporaryDirectory() as tmpdir:
            draft = Path(tmpdir) / "a.md"
            draft.write_text("Hola.\n", encoding="utf-8")
            err2 = io.StringIO()
            with redirect_stderr(err2):
                rc2 = main([str(draft), "--rules", "no-existe-rules.json"])
            self.assertEqual(rc2, 1)
            self.assertIn("error:", err2.getvalue())

    def test_cli_sarif_export_and_strict_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            draft = Path(tmpdir) / "doc con espacios.md"
            draft.write_text("En 2026 la latencia fue 12ms sin fuente.\n", encoding="utf-8")
            sarif_out = Path(tmpdir) / "out.sarif"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(draft), "--sarif", str(sarif_out), "--strict-source"])
            self.assertEqual(rc, 2)
            self.assertTrue(sarif_out.is_file())
            sarif = json.loads(sarif_out.read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertEqual(len(sarif["runs"][0]["results"]), 1)
            self.assertEqual(sarif["runs"][0]["results"][0]["ruleId"], "SUPOSICION_SIN_FUENTE")
            self.assertEqual(sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"], 1)

    def test_report_invariants_hold_for_sarif_and_directory(self) -> None:
        rep = audit_text("Según Gartner en 2026 el 90% falla.\nEl 50% pasó (fuente: logs).\n")
        assert_report_invariants(rep)
        sarif = format_sarif_report(rep, file_label="demo.md")
        self.assertEqual(sarif["version"], "2.1.0")
        self.assertEqual(len(sarif["runs"][0]["results"]), 2)

    def test_sources_grounds_matching_metrics_and_counts_grounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_json = Path(tmpdir) / "metrics.json"
            src_json.write_text(
                json.dumps({"savings": "$50,000", "adoption": "87%", "latency": "12ms"}),
                encoding="utf-8",
            )
            corpus = load_sources([src_json])
            text = (
                "El equipo ahorra $50,000 con 87% de adopción.\n"
                "La latencia bajó a 99ms en pruebas.\n"
            )
            rep = audit_text(text, sources=corpus)
            assert_report_invariants(rep)
            self.assertEqual(rep.grounded_claims_count, 1)
            self.assertEqual(rep.total_claims, 1)
            self.assertEqual(rep.findings[0].line, 2)
            self.assertIn("numeric_metric", rep.findings[0].signals)

    def test_sources_flags_phantom_url_and_file_citations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_md = Path(tmpdir) / "evidence.md"
            src_md.write_text(
                "Fuente oficial: https://docs.example.org/valid\nArchivo revisado: src/real_module.py\n",
                encoding="utf-8",
            )
            corpus = load_sources([src_md])
            text = (
                "Ver detalles en https://docs.example.org/valid y src/real_module.py.\n"
                "Según https://fake.example.org/ghost el sistema mejora.\n"
                "Revisar docs/inexistente.md para más datos.\n"
            )
            rep = audit_text(text, sources=corpus)
            assert_report_invariants(rep)
            phantoms = [f for f in rep.findings if f.category == "PHANTOM_CITATION"]
            self.assertEqual(len(phantoms), 2)
            self.assertEqual(phantoms[0].line, 2)
            self.assertEqual(phantoms[0].severity, "critical")
            self.assertEqual(phantoms[1].line, 3)
            self.assertEqual(phantoms[1].severity, "high")

    def test_sources_directory_and_repeatable_cli_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = Path(tmpdir) / "corpus"
            src_dir.mkdir()
            (src_dir / "notes.txt").write_text("Throughput medido: 420ms y 75%.\n", encoding="utf-8")
            extra_json = Path(tmpdir) / "extra.json"
            extra_json.write_text(json.dumps({"url": "https://valid.example.com/ok"}), encoding="utf-8")
            draft = Path(tmpdir) / "draft.md"
            draft.write_text(
                "El throughput fue 420ms con 75% de éxito.\n"
                "Referencia: https://phantom.example.com/404\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(draft), "--sources", str(src_dir), "--sources", str(extra_json), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["grounded_claims_count"], 1)
            self.assertEqual(payload["counts"]["PHANTOM_CITATION"], 1)

    def test_redact_unverified_wraps_high_and_critical_only(self) -> None:
        text = (
            "En 2026 se publicó el borrador.\n"
            "Según un estudio de Gartner el 87% ahorra $50,000.\n"
            "El archivo tiene 67 registros (fuente: logs.csv).\n"
        )
        rep = audit_text(text)
        redacted = redact_unverified(text, rep)
        self.assertIn("[NEEDS_VERIFICATION: Según un estudio de Gartner el 87% ahorra $50,000.]", redacted)
        self.assertNotIn("[NEEDS_VERIFICATION: En 2026", redacted)
        self.assertNotIn("[NEEDS_VERIFICATION: El archivo tiene 67 registros", redacted)

    def test_cli_redact_out_writes_redacted_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            draft = Path(tmpdir) / "draft.md"
            draft.write_text("La API siempre responde en 12ms.\n", encoding="utf-8")
            out_redacted = Path(tmpdir) / "redacted.md"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(draft), "--redact-out", str(out_redacted)])
            self.assertEqual(rc, 0)
            content = out_redacted.read_text(encoding="utf-8")
            self.assertIn("[NEEDS_VERIFICATION: La API siempre responde en 12ms.]", content)

    def test_baseline_write_and_filter_single_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            draft = Path(tmpdir) / "draft.md"
            draft.write_text("El 90% de los usuarios prefiere esta función.\n", encoding="utf-8")
            baseline_path = Path(tmpdir) / "baseline.json"

            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = main([str(draft), "--write-baseline", str(baseline_path)])
            self.assertEqual(rc1, 0)
            self.assertTrue(baseline_path.is_file())

            # Same file with baseline -> 0 findings, passes --fail-above 0
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main([str(draft), "--baseline", str(baseline_path), "--json", "--fail-above", "0"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["total_claims"], 0)

            # Adding a new claim triggers exit code 2
            draft.write_text(
                "El 90% de los usuarios prefiere esta función.\n"
                "Según Gartner ahorra $50,000.\n",
                encoding="utf-8",
            )
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = main([str(draft), "--baseline", str(baseline_path), "--fail-above", "0"])
            self.assertEqual(rc3, 2)

    def test_cli_scan_dir_with_sources_and_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            docs = Path(tmpdir) / "docs"
            docs.mkdir()
            (docs / "a.md").write_text("El ahorro fue $1,200 y la tasa 33%.\n", encoding="utf-8")
            (docs / "b.md").write_text("Siempre garantiza cero errores.\n", encoding="utf-8")
            src = Path(tmpdir) / "source.txt"
            src.write_text("Ahorro verificado: $1,200 (33%).\n", encoding="utf-8")
            baseline_path = Path(tmpdir) / "dir-baseline.json"

            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = main(["scan-dir", str(docs), "--sources", str(src), "--write-baseline", str(baseline_path), "--json"])
            self.assertEqual(rc1, 0)
            p1 = json.loads(buf1.getvalue())
            self.assertEqual(p1["grounded_claims_count"], 1)
            self.assertEqual(p1["total_claims"], 1)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["scan-dir", str(docs), "--sources", str(src), "--baseline", str(baseline_path), "--fail-above", "0"])
            self.assertEqual(rc2, 0)

    def test_cli_missing_sources_and_invalid_baseline_return_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            draft = Path(tmpdir) / "a.md"
            draft.write_text("Hola.\n", encoding="utf-8")
            bad_baseline = Path(tmpdir) / "bad.json"
            bad_baseline.write_text("{not-json", encoding="utf-8")

            err1 = io.StringIO()
            with redirect_stderr(err1):
                rc1 = main([str(draft), "--sources", "ruta-no-existe-xyz"])
            self.assertEqual(rc1, 1)

            err2 = io.StringIO()
            with redirect_stderr(err2):
                rc2 = main([str(draft), "--baseline", str(bad_baseline)])
            self.assertEqual(rc2, 1)

    def test_version_is_2_0_0(self) -> None:
        self.assertEqual(__version__, "2.2.0")



class TraceAndLinkTests(unittest.TestCase):
    def _jsonl(self, d, rows):
        p = Path(d) / "t.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return str(p)

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_version_220(self):
        self.assertEqual(__version__, "2.2.0")

    def test_grounded_trace_full_coverage(self):
        r = audit_traces([(1, {"context": "Revenue grew 12% in 2023.", "answer": "Revenue grew 12% in 2023."})])
        self.assertEqual(r.traces[0].grounding_coverage, 100.0)
        self.assertEqual(r.flagged_traces, 0)

    def test_numerical_drift_detected(self):
        r = audit_traces([(1, {"context": "Revenue grew 12%.", "answer": "Revenue grew 45%."})])
        cats = [f["category"] for f in r.traces[0].findings]
        self.assertIn("NUMERICAL_DRIFT", cats)
        self.assertLess(r.traces[0].grounding_coverage, 100.0)

    def test_context_list_supported(self):
        r = audit_traces([(1, {"context": ["a 7 b", "c 9 d"], "answer": "Values 7 and 9."})])
        self.assertEqual(r.traces[0].grounding_coverage, 100.0)

    def test_phantom_citation(self):
        r = audit_traces([(1, {"context": "text", "answer": "See [3] and (Smith, 2024) and https://x.io/a."})])
        n = [f for f in r.traces[0].findings if f["category"] == "PHANTOM_CITATION"]
        self.assertEqual(len(n), 3)

    def test_supported_citation_not_flagged(self):
        r = audit_traces([(1, {"context": "Source [1] says hi", "answer": "Hi [1]."})])
        self.assertEqual(r.traces[0].findings, [])

    def test_summary_to_dict_json(self):
        r = audit_traces([(1, {"answer": "Plain."}), (2, {"context": "x", "answer": "It is 99."})])
        d = json.loads(r.to_json())
        self.assertEqual(d["total_traces"], 2)
        self.assertEqual(d["flagged_traces"], 1)
        self.assertEqual(r.to_dict()["min_grounding_coverage"], d["min_grounding_coverage"])
        self.assertIn("| Trace |", format_markdown_trace_report(r))

    def test_cli_trace_jsonl_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._jsonl(d, [{"id": "a", "context": "n 5", "answer": "n 5"}])
            code, out, _ = self._run(["trace-jsonl", p, "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["traces"][0]["id"], "a")

    def test_cli_min_grounding_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._jsonl(d, [{"context": "n 5", "answer": "n 77"}])
            code, _, _ = self._run(["trace-jsonl", p, "--min-grounding", "90"])
            self.assertEqual(code, 2)
            code, _, _ = self._run(["trace-jsonl", p, "--min-grounding", "0"])
            self.assertEqual(code, 0)

    def test_cli_trace_fail_above_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._jsonl(d, [{"context": "n 5", "answer": "n 77"}])
            rep = str(Path(d) / "o" / "r.md")
            code, _, _ = self._run(["trace-jsonl", p, "--fail-above", "5", "--report", rep])
            self.assertEqual(code, 2)
            self.assertTrue(Path(rep).is_file())

    def test_cli_trace_bad_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.jsonl"
            p.write_text("{nope\n", encoding="utf-8")
            code, _, err = self._run(["trace-jsonl", str(p)])
            self.assertEqual(code, 1)
            self.assertIn("error", err)

    def test_verify_links(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "ok.md").write_text("x", encoding="utf-8")
            md = "[a](./ok.md) [b](./missing.md) [c](https://e.com) [d](#top) [e](mailto:a@b.c) [f](ok.md#s)"
            res = verify_local_markdown_links(md, Path(d))
            self.assertEqual([r["target"] for r in res], ["./missing.md"])

    def test_cli_check_links_single_and_scan_dir(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "doc.md"
            f.write_text("See [x](./gone.md).\n", encoding="utf-8")
            code, out, _ = self._run([str(f), "--check-links"])
            self.assertEqual(code, 0)
            self.assertIn("DEAD_LOCAL_REFERENCE", out)
            code, out, _ = self._run([str(f), "--check-links", "--json"])
            self.assertEqual(json.loads(out)["dead_local_references"][0]["target"], "./gone.md")
            code, out, _ = self._run(["scan-dir", d, "--check-links", "--json"])
            self.assertEqual(json.loads(out)["dead_local_references"][0]["file"], "doc.md")
            code, out, _ = self._run([str(f)])
            self.assertNotIn("DEAD_LOCAL_REFERENCE", out)


class SkillPackagingTests(unittest.TestCase):
    ROOT = Path(__file__).resolve().parent.parent

    def test_run_py_launcher(self) -> None:
        import subprocess

        proc = subprocess.run(
            [sys.executable, str(self.ROOT / "run.py"), "--help"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("ahaudit", proc.stdout.lower())

    def test_skill_md_and_plugin_manifest(self) -> None:
        root_skill = (self.ROOT / "SKILL.md").read_text(encoding="utf-8")
        self.assertTrue(root_skill.startswith("---\n"))
        self.assertIn("name: ahaudit", root_skill)
        self.assertIn("ES:", root_skill)
        self.assertIn("EN:", root_skill)
        for rel in ("skills/ahaudit/SKILL.md", ".agents/skills/ahaudit/SKILL.md"):
            self.assertEqual((self.ROOT / rel).read_text(encoding="utf-8"), root_skill)
        plugin = json.loads((self.ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(plugin["name"], "anti-hallucination-auditor")
        self.assertEqual(plugin["version"], __version__)
        self.assertEqual(plugin["license"], "Apache-2.0")
        self.assertEqual(plugin["network"], {"hosts": []})
        self.assertEqual(plugin["skills"], "./skills")


if __name__ == "__main__":
    unittest.main()
