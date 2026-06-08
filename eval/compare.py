from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path


def compare_reports(current_path: Path, baseline_path: Path, max_f1_drop: float) -> tuple[bool, float, float]:
    current = json.loads(current_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    current_f1 = float(current["metrics"]["f1"])
    baseline_f1 = float(baseline["metrics"]["f1"])
    return current_f1 >= baseline_f1 - max_f1_drop, current_f1, baseline_f1


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare benchmark F1 against a baseline.")
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--max-f1-drop", type=float, default=0.02)
    args = parser.parse_args(argv)
    ok, current_f1, baseline_f1 = compare_reports(args.current, args.baseline, args.max_f1_drop)
    print(f"current_f1={current_f1:.4f} baseline_f1={baseline_f1:.4f}")
    if not ok:
        raise SystemExit(
            f"F1 dropped by {baseline_f1 - current_f1:.4f}, "
            f"exceeding allowed drop {args.max_f1_drop:.4f}"
        )


if __name__ == "__main__":
    main()


__all__ = ["compare_reports"]
