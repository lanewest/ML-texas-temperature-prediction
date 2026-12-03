"""Local whitelisted delivery, separate from instruction/submission readiness."""

import datetime
import shutil
from pathlib import Path, PurePosixPath
from .artifacts import (
    ROOT,
    WorkflowError,
    atomic_json,
    read_json,
    file_hash,
    hash_object,
)
from . import final_experiments as ex


def checked_entry(root, relative):
    # Accept only declared package files within the permitted source directory.
    original_root = Path(root)
    root = original_root.resolve()
    p = PurePosixPath(relative)
    if (
        p.is_absolute()
        or ".." in p.parts
        or any(part.startswith(".") for part in p.parts)
    ):
        raise WorkflowError("Unsafe package path")
    if not p.parts or p.parts[0] not in [
        "scripts",
        "configs",
        "tests",
        "figures",
        "evidence",
        "README.md",
        "REPRODUCE.md",
        "requirements.txt",
        "ProjectProposal.md",
        "report.pdf",
        "report.md",
        "claims.json",
        "reporting_provenance.json",
    ]:
        raise WorkflowError("File is outside package whitelist")
    if p.suffix not in [".py", ".json", ".txt", ".md", ".pdf", ".png"]:
        raise WorkflowError("Forbidden package file type")
    path = root / relative
    if any(
        (root / Path(*p.parts[:i])).is_symlink() for i in range(1, len(p.parts) + 1)
    ) or not path.resolve().is_relative_to(root):
        raise WorkflowError("Package symlink/escape rejected")
    if not path.is_file():
        raise WorkflowError("Package entry missing: " + relative)
    return original_root / relative


def instruction_status(value):
    # Keep the document-requirement review separate from package preparation.
    if value is None or value.get("status") != "verified":
        return {
            "instructions_status": "unverified",
            "submission_ready": False,
            "final_deadline": None,
            "timezone": None,
            "individual_checklists": [],
            "instruction_evidence_sha256": None,
        }
    required = [
        "source",
        "verified_at",
        "final_deadline",
        "timezone",
        "allowed_format",
        "participants",
        "evidence",
    ]
    if (
        any(not value.get(k) for k in required)
        or value["allowed_format"]
        not in ["proposal_plus_scripts", "proposal_and_scripts"]
        or not isinstance(value["participants"], list)
    ):
        raise WorkflowError(
            "Verified instructions require source/time/deadline/format/participants/evidence"
        )
    if any(type(value[k]) is not str for k in required if k != "participants") or any(
        type(p) is not str or not p.strip() for p in value["participants"]
    ):
        raise WorkflowError(
            "Instruction references, dates, evidence and participant names must be nonempty strings"
        )
    from zoneinfo import ZoneInfo

    try:
        ZoneInfo(value["timezone"])
        for k in ["verified_at", "final_deadline"]:
            if datetime.datetime.fromisoformat(value[k]).tzinfo is None:
                raise ValueError("Timezone required")
    except (ValueError, KeyError) as e:
        raise WorkflowError("Invalid verified instruction dates/timezone") from e
    return {
        "instructions_status": "verified",
        "submission_ready": True,
        "final_deadline": value["final_deadline"],
        "timezone": value["timezone"],
        "instruction_evidence": value,
        "instruction_evidence_sha256": hash_object(value),
        "individual_checklists": [
            {
                "participant": p,
                "required_materials": [
                    "report.pdf",
                    "ProjectProposal.md",
                    "Python source and reproduction guide",
                ],
                "external_submission": False,
            }
            for p in value["participants"]
        ],
    }


def package_artifacts(
    run, report, proposal, output, instructions=None, require_submission_ready=False
):
    # Copy only whitelisted, verified report artifacts into the handoff package.
    root = Path(run).resolve()
    report = Path(report).resolve()
    output = Path(output).resolve()
    freeze, _ = ex.load_frozen(root)
    ex.verify_final(root)
    ex.validate_checkpoint(
        report / "report_completion.json",
        required=["report.pdf", "claims.json", "qa/visual_review.json"],
    )
    if read_json(report / "reporting_provenance.json")["scientific_id"] != root.name:
        raise WorkflowError("Package report is from a different experiment")
    status = instruction_status(read_json(instructions) if instructions else None)
    if require_submission_ready and not status["submission_ready"]:
        raise WorkflowError(
            "Current delivery instructions are unverified", 2, "instructions_unverified"
        )
    if output.exists():
        raise WorkflowError(
            "Package requires a fresh destination", 2, "occupied_output"
        )
    output.mkdir(parents=True)
    entries = {}

    # Validate every copied file and record its role and checksum.
    def copy(source, name, base):
        source = checked_entry(base, str(Path(source).relative_to(base)))
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        entries[name] = file_hash(destination)

    for directory, pattern in [
        ("scripts", "*.py"),
        ("configs", "*.json"),
        ("tests", "*.py"),
    ]:
        for path in sorted((ROOT / directory).rglob(pattern)):
            copy(path, str(path.relative_to(ROOT)), ROOT)
    for name in ["README.md", "requirements.txt"]:
        copy(ROOT / name, name, ROOT)
    proposal = Path(proposal)
    if (
        proposal.is_symlink()
        or not proposal.is_file()
        or proposal.name != "ProjectProposal.md"
    ):
        raise WorkflowError("Required local proposal missing/invalid")
    copy(proposal, "ProjectProposal.md", proposal.parent)
    for name in ["report.pdf", "report.md", "claims.json", "reporting_provenance.json"]:
        copy(report / name, name, report)
    for directory in ["figures", "evidence"]:
        for path in sorted((report / directory).rglob("*")):
            if path.is_file():
                copy(path, str(path.relative_to(report)), report)
    guide = """# Reproduce the daily forecast evaluation

Use Python 3.13.7 on macOS ARM64 with the pinned requirements and original scientific environment recorded in evidence/final_freeze.json. Create a virtual environment and install requirements.txt. Poppler is also required for report QA. Set OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1 and MPLCONFIGDIR to a writable cache directory.

Raw NOAA data and accepted preparation/history/comparison/selection artifacts are external prerequisites; data and fitted model binaries are deliberately absent. Obtain the exact hash-bound files from the project owner; do not substitute a different download. Use --relocation-map for moved legacy paths and validate exact bytes. Full commands and historical preparation commands are in README.md. A new model must be rebuilt from pretest rows, never loaded from this package. Preserve the fixed final policy: no retuning based on evaluation outcomes.

For a fresh, isolated evaluation directory run scripts/run_final_evaluation.py with --source, --history-manifest, --comparison-run, --selection-run, --selection-reports, --config configs/final_evaluation.json, --output and --reports-output. Run stages freeze, refit, score, summarize, replay, verify in order; all after freeze require --resume. This authorizes one primary plus one independent replay in that isolated lineage. Existing accepted experiments only reuse their checkpoints. Changed scientific runtime requires explicit pre-exposure migration; post-exposure migration is rejected.

Run scripts/build_final_report.py --run RUN --reports-output FRESH_REPORT_ROOT. Inspect every qa/page image, then use --accept-visual-review RECEIPT.json binding PDF/page hashes and reviewer. No fitting occurs during rendering. Run scripts/package_final_artifacts.py --run RUN --report REPORT --proposal ProjectProposal.md --output FRESH_PACKAGE. Missing current delivery instructions leave submission_ready=false. No command submits or uploads.

Validate source independently using python -B -m unittest discover -s tests. Controlled fixtures rebuild without any original fitted binary; do not launch a third real fit merely to validate this package.
"""
    (output / "REPRODUCE.md").write_text(guide)
    entries["REPRODUCE.md"] = file_hash(output / "REPRODUCE.md")
    quickstart = ROOT / "specs/003-final-evaluation/quickstart.md"
    manifest = {
        "schema_version": 1,
        "scientific_id": root.name,
        "fixture": bool(freeze["config"].get("fixture")),
        "scientific_status": "passed",
        "diagnostics_status": "passed",
        "reproducibility_status": "passed",
        "report_status": "passed",
        "package_status": "prepared",
        "external_submission": False,
        **status,
        "instruction_input_sha256": file_hash(instructions) if instructions else None,
        "report_completion_sha256": file_hash(report / "report_completion.json"),
        "entries": entries,
        "documentation_provenance": {
            "README.md": entries["README.md"],
            "REPRODUCE.md": entries["REPRODUCE.md"],
            "source_quickstart_sha256": (
                file_hash(quickstart) if quickstart.exists() else None
            ),
        },
    }
    for name, digest in entries.items():
        if file_hash(checked_entry(output, name)) != digest:
            raise WorkflowError("Packaged bytes changed")
    atomic_json(output / "manifest.json", manifest)
    return {
        "status": "prepared",
        "package_directory": str(output),
        "files": len(entries),
        "submission_ready": status["submission_ready"],
        "final_deadline": status["final_deadline"],
        "external_submission": False,
    }
