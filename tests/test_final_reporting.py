"""Claims, PDF readiness and local package safeguards."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from tests.test_final import config
from scripts.forecasting.artifacts import atomic_json, WorkflowError, file_hash


class FinalClaimTests(unittest.TestCase):
    def source(self, p):
        path = p / "metrics.json"
        atomic_json(
            path,
            {
                "n": 3,
                "key_sha256": "p" * 64,
                "period": {"start": "2021-01-01", "end": "2025-12-31"},
                "overall": {"methods": {"selected": {"mae_c": 1.25, "mae_skill": 0.1}}},
            },
        )
        return path

    def test_claim_source_context_precision_and_corruption(self):
        from scripts.forecasting.final_reporting import ClaimRegistry

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            source = self.source(p)
            registry = ClaimRegistry({"metrics": source}, config()["reporting"], root=p)
            text = registry.add(
                "mae", "metrics", "/overall/methods/selected/mae_c", "temperature"
            )
            self.assertEqual(text, "1.250000")
            registry.verify()
            for field, value in [
                ("method", "persistence"),
                ("units", "Fahrenheit"),
                ("period", {"start": "2020-01-01", "end": "2025-12-31"}),
                ("population_sha256", "bad"),
                ("full_value", 2.25),
                ("formatted_value", "2.250000"),
                ("precision", 2),
            ]:
                records = copy.deepcopy(registry.records)
                records[0][field] = value
                with self.subTest(field=field), self.assertRaises(WorkflowError):
                    registry.verify(records)
            atomic_json(
                source, {"n": 3, "overall": {"methods": {"selected": {"mae_c": 2.25}}}}
            )
            with self.assertRaises(WorkflowError):
                registry.verify()

    def test_date_context_cannot_bypass_numeric_formatter(self):
        from scripts.forecasting.final_reporting import ClaimRegistry

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            registry = ClaimRegistry(
                {"metrics": self.source(p)}, config()["reporting"], root=p
            )
            self.assertEqual(
                registry.add("start", "metrics", "/period/start", "context"),
                "2021-01-01",
            )
            registry.verify()
            with self.assertRaises(WorkflowError):
                registry.add(
                    "bypass", "metrics", "/overall/methods/selected/mae_c", "context"
                )

    def test_wrong_kind_or_units_never_silently_formats(self):
        from scripts.forecasting.final_reporting import ClaimRegistry

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            registry = ClaimRegistry(
                {"metrics": self.source(p)}, config()["reporting"], root=p
            )
            with self.assertRaises(WorkflowError):
                registry.add(
                    "bad", "metrics", "/overall/methods/selected/mae_c", "count"
                )
            with self.assertRaises(WorkflowError):
                registry.add(
                    "bad",
                    "metrics",
                    "/overall/methods/selected/mae_c",
                    "temperature",
                    units="Fahrenheit",
                )


class FinalVisualReceiptTests(unittest.TestCase):
    def test_visual_receipt_binds_every_page_and_pdf(self):
        from scripts.forecasting.final_reporting import validate_visual_receipt

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p / "report.pdf").write_bytes(b"%PDF fixture")
            (p / "page-1.png").write_bytes(b"PNG fixture")
            qa = {
                "pdf_sha256": file_hash(p / "report.pdf"),
                "pages": [
                    {
                        "page": 1,
                        "image": "page-1.png",
                        "sha256": file_hash(p / "page-1.png"),
                    }
                ],
            }
            receipt = {
                "reviewer": "fixture reviewer",
                "pdf_sha256": qa["pdf_sha256"],
                "pages": [
                    {
                        "page": 1,
                        "image_sha256": qa["pages"][0]["sha256"],
                        "status": "passed",
                    }
                ],
            }
            validate_visual_receipt(p, qa, receipt)
            bad = copy.deepcopy(receipt)
            bad["pages"] = []
            with self.assertRaises(WorkflowError):
                validate_visual_receipt(p, qa, bad)
            (p / "report.pdf").write_bytes(b"changed")
            with self.assertRaises(WorkflowError):
                validate_visual_receipt(p, qa, receipt)


class FinalPackageTests(unittest.TestCase):
    def test_whitelist_rejects_traversal_symlinks_and_forbidden_inputs(self):
        from scripts.forecasting.final_packaging import checked_entry

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "root"
            root.mkdir()
            (root / "scripts").mkdir()
            (root / "scripts/ok.py").write_text("print(1)")
            self.assertEqual(
                checked_entry(root, "scripts/ok.py"), root / "scripts/ok.py"
            )
            for name in [
                "../outside",
                ".agents/private.md",
                "specs/spec.md",
                "data/raw.csv",
                "model.joblib",
                ".env",
            ]:
                with self.subTest(name=name), self.assertRaises(WorkflowError):
                    checked_entry(root, name)
            outside = Path(directory) / "outside.py"
            outside.write_text("outside")
            (root / "scripts/link.py").symlink_to(outside)
            with self.assertRaises(WorkflowError):
                checked_entry(root, "scripts/link.py")

    def test_verified_instructions_are_separate_from_prepared_package(self):
        from scripts.forecasting.final_packaging import instruction_status

        status = instruction_status(None)
        self.assertFalse(status["submission_ready"])
        self.assertIsNone(status["final_deadline"])
        incomplete = {"status": "verified", "final_deadline": "2026-12-10"}
        with self.assertRaises(WorkflowError):
            instruction_status(incomplete)
        valid = {
            "status": "verified",
            "source": "owner-provided current instructions",
            "verified_at": "2026-11-30T12:00:00-06:00",
            "final_deadline": "2026-12-10T23:59:00-06:00",
            "timezone": "America/Chicago",
            "allowed_format": "proposal_plus_scripts",
            "participants": ["Fixture Participant"],
            "evidence": "Explicit controlled fixture, not actual course instructions.",
        }
        status = instruction_status(valid)
        self.assertTrue(status["submission_ready"])
        self.assertEqual(
            status["individual_checklists"][0]["participant"], "Fixture Participant"
        )
        from scripts.forecasting.artifacts import hash_object

        self.assertEqual(status["instruction_evidence_sha256"], hash_object(valid))
        for participants in [[1], [False], [" "]]:
            bad = copy.deepcopy(valid)
            bad["participants"] = participants
            with self.assertRaises(WorkflowError):
                instruction_status(bad)


class FinalReportWorkflowTests(unittest.TestCase):
    def test_full_fixture_rendering_keeps_visual_review_pending(self):
        from tests.test_final_cli import final_fixture, FinalPipelineTests
        from scripts.forecasting.final_reporting import build_report, ClaimRegistry
        from scripts.forecasting.final_packaging import package_artifacts
        from scripts.forecasting.artifacts import read_json

        with tempfile.TemporaryDirectory() as directory:
            paths = final_fixture(directory)
            for stage in ["freeze", "refit", "score", "summarize", "replay", "verify"]:
                result = FinalPipelineTests.command(
                    None, paths, stage, *(["--resume"] if stage != "freeze" else [])
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                root = Path(json.loads(result.stdout)["run_directory"])
            result = build_report(root, Path(directory) / "review")
            out = Path(result["report_directory"])
            self.assertEqual(result["status"], "awaiting_visual_review")
            self.assertFalse((out / "report_completion.json").exists())
            self.assertEqual(len(list((out / "figures").glob("*.png"))), 4)
            self.assertEqual(len(list((out / "figures").glob("*.pdf"))), 4)
            for name in [
                "final-comparison",
                "predicted-observed",
                "seasonal-errors",
                "representative-series",
            ]:
                sidecar = read_json(out / "figures" / (name + ".json"))
                self.assertEqual(sidecar["units"], "degrees Celsius")
                self.assertEqual(sidecar["scientific_id"], root.name)
                self.assertEqual(
                    sidecar["png_sha256"], file_hash(out / "figures" / (name + ".png"))
                )
            claims = read_json(out / "claims.json")
            registry = ClaimRegistry(
                claims["sources"], read_json(paths["config"])["reporting"], out
            )
            registry.records = claims["claims"]
            registry.verify()
            with self.assertRaises(WorkflowError):
                package_artifacts(
                    root, out, Path("ProjectProposal.md"), Path(directory) / "package"
                )
            qa = read_json(out / "qa/rendering.json")
            self.assertGreater(len(qa["pages"]), 0)
            (out / "report.pdf").write_bytes(b"tampered PDF")
            receipt = Path(directory) / "receipt.json"
            atomic_json(
                receipt,
                {
                    "reviewer": "controlled fixture",
                    "pdf_sha256": qa["pdf_sha256"],
                    "pages": [],
                },
            )
            with self.assertRaises(WorkflowError):
                build_report(root, Path(directory) / "review", receipt)
