from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ahaudit.auditor import audit_text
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


if __name__ == "__main__":
    unittest.main()
