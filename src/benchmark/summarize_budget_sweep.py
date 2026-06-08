#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

STAGES = ["bc_all", "ppo_all", "bc_id", "ppo_id", "bc_ood", "ppo_ood"]
METRICS = [
    "mean_pre_error_mha",
    "mean_post_error_mha",
    "success_1p6mha_pre",
    "success_1p6mha_post",
    "mean_final_opt_gain",
    "mean_improvement",
]


def _metric_value(obj: Dict[str, Any], key: str):
    val = obj.get(key)
    if isinstance(val, dict):
        return val.get("mean")
    return val


def latest_result_file(budget_dir: Path) -> Path:
    candidates = sorted(budget_dir.glob("benchmark_*/benchmark_results.json"))
    if not candidates:
        raise FileNotFoundError(f"No benchmark_results.json under {budget_dir}")
    return candidates[-1]


def summarize(root: Path, protocol: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for budget_dir in sorted(root.glob("eval_budget_*")):
        try:
            budget = int(budget_dir.name.rsplit("_", 1)[-1])
        except Exception:
            continue
        result_file = latest_result_file(budget_dir)
        data = json.loads(result_file.read_text())
        proto = data.get("aggregate", {}).get(protocol, {})
        for mode in ["hetero", "homo"]:
            mode_data = proto.get(mode, {})
            for stage in STAGES:
                stage_data = mode_data.get(stage, {})
                if not stage_data:
                    continue
                row = {
                    "budget": budget,
                    "protocol": protocol,
                    "mode": mode,
                    "stage": stage,
                    "result_file": str(result_file),
                }
                for metric in METRICS:
                    row[metric] = _metric_value(stage_data, metric)
                rows.append(row)
    rows.sort(key=lambda r: (r["budget"], r["mode"], r["stage"]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize multi-budget benchmark outputs into CSV/JSON.")
    parser.add_argument("--root", required=True, help="Budget sweep output root containing eval_budget_* dirs")
    parser.add_argument("--protocol", default="paper_small")
    parser.add_argument("--out_csv", default=None)
    parser.add_argument("--out_json", default=None)
    args = parser.parse_args()

    root = Path(args.root)
    rows = summarize(root, args.protocol)
    out_csv = Path(args.out_csv) if args.out_csv else root / "budget_summary.csv"
    out_json = Path(args.out_json) if args.out_json else root / "budget_summary.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2, sort_keys=True))
    if rows:
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        out_csv.write_text("")
    print(json.dumps({"rows": len(rows), "csv": str(out_csv), "json": str(out_json)}, indent=2))


if __name__ == "__main__":
    main()
