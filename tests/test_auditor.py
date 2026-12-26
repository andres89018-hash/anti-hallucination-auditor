from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ahaudit.auditor import assert_report_invariants, audit_directory, audit_text, format_sarif_report, load_rules
from ahaudit.cli import main
from ahaudit.prompt import build_audit_prompt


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


if __name__ == "__main__":
    unittest.main()
