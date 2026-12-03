"""Render a saved-evidence report and accept its explicit visual-review receipt."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.forecasting.final_reporting import build_report


def main():
    # Parse report destinations and build or visually accept a source-bound report.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reports-output", type=Path, required=True)
    parser.add_argument("--accept-visual-review", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                build_report(
                    args.run,
                    args.reports_output,
                    args.accept_visual_review,
                    args.config,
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
                    "error_code": getattr(e, "error_code", "report_failure"),
                }
            ),
            file=sys.stderr,
        )
        return getattr(e, "code", 5)


if __name__ == "__main__":
    raise SystemExit(main())
