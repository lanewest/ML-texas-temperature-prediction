"""Prepare local artifacts without uploading, submitting or changing Git."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.forecasting.final_packaging import package_artifacts


def main():
    # Parse packaging options and copy only accepted handoff artifacts.
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["run", "report", "proposal", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--instructions", type=Path)
    parser.add_argument("--require-submission-ready", action="store_true")
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                package_artifacts(
                    args.run,
                    args.report,
                    args.proposal,
                    args.output,
                    args.instructions,
                    args.require_submission_ready,
                ),
                allow_nan=False,
            )
        )
        return 0
    except Exception as e:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "error": str(e),
                    "error_code": getattr(e, "error_code", "package_failure"),
                }
            ),
            file=sys.stderr,
        )
        return getattr(e, "code", 5)


if __name__ == "__main__":
    raise SystemExit(main())
