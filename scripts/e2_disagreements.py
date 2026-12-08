#!/usr/bin/env python
"""E2: compare Stage-1 B8 and Stage-2 SelfCheck-NLI detector decisions."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CASCADE = ROOT / "results" / "cascade"
INPUT = CASCADE / "per_answer.parquet"
REPORT = CASCADE / "report.json"
OUT = ROOT / "results" / "e2"


def get_primary_thresholds(report):
    targets = report.get("targets", [])
    if isinstance(targets, dict):
        targets = list(targets.values())
    if not targets:
        raise ValueError("No target results found in cascade report.json")
    chosen = min(
        targets,
        key=lambda x: abs(float(x.get("target_recall", 0.90)) - 0.90)
    )
    thresholds = chosen.get("cascade_thresholds", {})
    if "b8" not in thresholds or "selfcheck_nli" not in thresholds:
        raise ValueError("Missing cascade B8/SelfCheck thresholds in report.json")
    return (
        float(thresholds["b8"]),
        float(thresholds["selfcheck_nli"]),
        float(chosen.get("target_recall", 0.90)),
    )


def main():
    for path in (INPUT, REPORT):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT)
    required = {
        "uid", "hallucinated", "b8_gradient_boosting", "selfcheck_nli"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    tau1, tau2, target = get_primary_thresholds(
        json.loads(REPORT.read_text(encoding="utf-8"))
    )
    df["label"] = pd.to_numeric(df["hallucinated"], errors="coerce")
    df["b8_score"] = pd.to_numeric(
        df["b8_gradient_boosting"], errors="coerce"
    )
    df["selfcheck_score"] = pd.to_numeric(
        df["selfcheck_nli"], errors="coerce"
    )
    df = df.dropna(subset=["label", "b8_score", "selfcheck_score"])
    df = df[df["label"].isin([0, 1])].copy()
    df = df[
        np.isfinite(df["b8_score"]) & np.isfinite(df["selfcheck_score"])
    ].copy()

    df["stage1_flags"] = df["b8_score"] >= tau1
    df["stage2_flags"] = df["selfcheck_score"] >= tau2
    df["disagreement"] = df["stage1_flags"] != df["stage2_flags"]

    def direction(row):
        if row["stage1_flags"] and not row["stage2_flags"]:
            return "stage1_only_flags"
        if row["stage2_flags"] and not row["stage1_flags"]:
            return "stage2_only_flags"
        return "agreement"

    df["disagreement_type"] = df.apply(direction, axis=1)
    disagreements = df[df["disagreement"]].copy()

    # Empty columns are intentionally provided for human review.
    disagreements["manual_category"] = ""
    disagreements["reviewer_notes"] = ""
    disagreements["adjudicated_label"] = ""

    cols = [
        c for c in [
            "uid", "subset", "label", "b8_score", "selfcheck_score",
            "stage1_flags", "stage2_flags", "disagreement_type",
            "stage2_called", "cascade_flagged",
            "manual_category", "reviewer_notes", "adjudicated_label",
        ] if c in disagreements.columns
    ]
    disagreements[cols].to_csv(
        OUT / "e2_disagreements_for_review.csv", index=False
    )

    type_counts = disagreements["disagreement_type"].value_counts().to_dict()
    summary = {
        "experiment": "E2 Stage-1 versus Stage-2 detector disagreements",
        "evaluation_rows_compared": int(len(df)),
        "disagreement_rows": int(len(disagreements)),
        "disagreement_rate": (
            float(len(disagreements) / len(df)) if len(df) else None
        ),
        "stage1_b8_threshold": tau1,
        "stage2_selfcheck_nli_threshold": tau2,
        "cascade_target_recall_setting": target,
        "disagreement_types": {k: int(v) for k, v in type_counts.items()},
        "label_method": "provisional NLI-derived labels",
        "manual_categories_assigned_automatically": False,
        "comparison_note": (
            "Both detector scores are compared on the same evaluation rows. "
            "The cascade operationally calls Stage 2 only for rows not flagged "
            "by Stage 1; Stage-2 scores on Stage-1-flagged rows are included "
            "here only because they are present in the saved precomputed "
            "evaluation artifact, for diagnostic disagreement analysis."
        ),
    }
    (OUT / "e2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    report_text = f"""# E2: Detector disagreement analysis

## Results

- Evaluation rows with both detector scores: {len(df)}
- Disagreements: {len(disagreements)}
- Disagreement rate: {summary['disagreement_rate']:.4f}
- Stage-1 B8 threshold: {tau1:.6f}
- Stage-2 SelfCheck-NLI threshold: {tau2:.6f}
- Threshold setting selected for target recall: {target:.0%}

| Disagreement type | Count |
|---|---:|
| Stage 1 flags, Stage 2 does not | {type_counts.get('stage1_only_flags', 0)} |
| Stage 2 flags, Stage 1 does not | {type_counts.get('stage2_only_flags', 0)} |

## Manual review

`e2_disagreements_for_review.csv` contains every disagreement and blank
columns for `manual_category`, `reviewer_notes`, and `adjudicated_label`.
No disagreement has been assigned a manual explanation automatically.

## Method note

Both scores are compared on the same saved evaluation rows. In live cascade
operation, Stage 2 is called only when Stage 1 does not flag an answer.
Stage-2 scores for Stage-1-flagged rows are used here only for diagnostic
comparison because the saved artifact contains precomputed scores for all rows.

Labels are provisional NLI-derived labels, not verified ground truth.
"""
    (OUT / "E2_report.md").write_text(report_text, encoding="utf-8")

    print("E2 completed.")
    print(json.dumps(summary, indent=2))
    print(f"Manual-review CSV: {OUT / 'e2_disagreements_for_review.csv'}")
    print(f"Outputs: {OUT}")


if __name__ == "__main__":
    main()
