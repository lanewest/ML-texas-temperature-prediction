"""Render validated saved fits with original provenance and explicit reporter identity.

This command never trains or relabels old fits as executions of current code.
Use a separate report root to preserve earlier compact reports.
"""

import argparse
from pathlib import Path
from forecasting.artifacts import (
    read_json,
    validate_manifest,
    hash_object,
    implementation_fingerprint,
    atomic_json,
    WorkflowError,
)
from forecasting.experiments import summarize_experiment


def main():
    # Render verified saved results without launching another model fit.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reports-output", type=Path, required=True)
    a = p.parse_args()
    root = a.run.resolve()
    try:
        experiment = read_json(root / "experiment.json")
        identity = experiment["identity"]
        payload = {
            k: experiment[k]
            for k in [
                "schema_version",
                "provenance",
                "preparation_identity",
                "prepared_sha256",
            ]
        }
        if hash_object(payload) != identity:
            raise WorkflowError("Saved experiment identity mismatch")
        validate_manifest(root / "completion.json", identity)
        validate_manifest(root / "population/completion.json", identity)
        out = a.reports_output.resolve() / identity
        if out.exists():
            raise WorkflowError("Use a new report destination", 2, "occupied_output")
        result = summarize_experiment(
            root, identity, experiment["config"], a.reports_output
        )
        report = read_json(out / "comparison.json")
        report["report_generation"] = {
            "implementation_sha256": implementation_fingerprint(),
            "mode": "saved_completed_fits",
            "additional_fits": 0,
            "fit_provenance": "Original saved experiment provenance retained; reporter implementation is recorded separately.",
        }
        atomic_json(out / "comparison.json", report)
        print(__import__("json").dumps(result))
    except WorkflowError as e:
        print(
            __import__("json").dumps(
                {"status": "failed", "error": str(e), "error_code": e.error_code}
            )
        )
        return e.code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
