#!/usr/bin/env python
"""E1: confidence-versus-correctness analysis for the Stage-1 B8 detector."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CASCADE = ROOT / "results" / "cascade"
INPUT = CASCADE / "per_answer.parquet"
REPORT = CASCADE / "report.json"
OUT = ROOT / "results" / "e1"
HIGH_CONFIDENCE = 0.80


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
    if "b8" not in thresholds:
        raise ValueError("Missing cascade_thresholds.b8 in report.json")
    return float(thresholds["b8"]), float(chosen.get("target_recall", 0.90))


def main():
    for path in (INPUT, REPORT):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT)
    required = {"uid", "hallucinated", "b8_gradient_boosting"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    tau1, target = get_primary_thresholds(
        json.loads(REPORT.read_text(encoding="utf-8"))
    )
    df["label"] = pd.to_numeric(df["hallucinated"], errors="coerce")
    df["stage1_probability"] = pd.to_numeric(
        df["b8_gradient_boosting"], errors="coerce"
    )
    df = df.dropna(subset=["label", "stage1_probability"])
    df = df[df["label"].isin([0, 1])].copy()
    df = df[np.isfinite(df["stage1_probability"])].copy()
    if not df["stage1_probability"].between(0, 1).all():
        raise ValueError("B8 Gradient Boosting values are not in [0,1].")

    y = df["label"].astype(int)
    p = df["stage1_probability"].astype(float)
    df["standalone_prediction_at_0_5"] = (p >= 0.5).astype(int)
    df["confidence"] = np.maximum(p, 1 - p)
    df["standalone_correct"] = (
        df["standalone_prediction_at_0_5"] == y
    )
    df["confidence_group"] = np.where(
        df["confidence"] >= HIGH_CONFIDENCE,
        "high_confidence",
        "lower_confidence",
    )
    df["correctness_group"] = np.where(
        df["standalone_correct"], "correct", "incorrect"
    )
    df["quadrant"] = (
        df["confidence_group"] + "_" + df["correctness_group"]
    )

    # Actual cascade routing: a Stage-1 non-flag is escalated, not certified safe.
    df["stage1_flagged_at_cascade_threshold"] = (
        p >= tau1
    )
    df["cascade_stage1_action"] = np.where(
        df["stage1_flagged_at_cascade_threshold"],
        "flag_immediately",
        "escalate_to_stage2",
    )

    counts = df["quadrant"].value_counts().to_dict()
    high_conf_errors = df[
        (df["confidence"] >= HIGH_CONFIDENCE)
        & (~df["standalone_correct"])
    ]
    high_conf_false_negatives = df[
        (df["confidence"] >= HIGH_CONFIDENCE)
        & (df["standalone_prediction_at_0_5"] == 0)
        & (y == 1)
    ]
    escalated_hallucinations = df[
        (~df["stage1_flagged_at_cascade_threshold"]) & (y == 1)
    ]

    export_cols = [
        c for c in [
            "uid", "subset", "label", "stage1_probability",
            "standalone_prediction_at_0_5", "confidence",
            "standalone_correct", "quadrant",
            "stage1_flagged_at_cascade_threshold", "cascade_stage1_action",
            "selfcheck_nli", "stage2_called", "cascade_flagged",
        ] if c in df.columns
    ]
    df[export_cols].to_csv(OUT / "e1_confidence_correctness.csv", index=False)

    summary = {
        "experiment": "E1 confidence versus correctness",
        "n": int(len(df)),
        "label_method": "provisional NLI-derived labels",
        "standalone_prediction_threshold": 0.5,
        "high_confidence_threshold": HIGH_CONFIDENCE,
        "cascade_stage1_threshold": tau1,
        "cascade_target_recall_setting": target,
        "quadrant_counts": {k: int(v) for k, v in counts.items()},
        "high_confidence_errors": int(len(high_conf_errors)),
        "high_confidence_false_negatives": int(len(high_conf_false_negatives)),
        "hallucinations_escalated_to_stage2": int(len(escalated_hallucinations)),
        "false_safe_certifications": None,
        "false_safe_explanation": (
            "Stage 1 does not certify low-scoring answers as safe; it routes "
            "them to Stage 2. Therefore an escalated hallucination is not a "
            "false-safe certification."
        ),
    }
    (OUT / "e1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    order = [
        "high_confidence_correct", "high_confidence_incorrect",
        "lower_confidence_correct", "lower_confidence_incorrect",
    ]
    values = [int(counts.get(k, 0)) for k in order]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        ["High conf.\ncorrect", "High conf.\nincorrect",
         "Lower conf.\ncorrect", "Lower conf.\nincorrect"],
        values,
    )
    ax.set_ylabel("Number of answers")
    ax.set_title("E1: Stage-1 confidence × correctness")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "e1_confidence_quadrants.png", dpi=160)
    plt.close(fig)

    report_text = f"""# E1: Confidence versus correctness

## Setup

- Evaluation rows: {len(df)}
- Stage-1 score: B8 Gradient Boosting probability of hallucination
- Standalone prediction threshold: 0.50
- High-confidence threshold: {HIGH_CONFIDENCE:.2f}
- Cascade Stage-1 routing threshold (90% target setting): {tau1:.6f}
- Labels: provisional NLI-derived labels, not verified ground truth

## Confidence/correctness quadrants

| Quadrant | Count |
|---|---:|
| High-confidence and correct | {counts.get('high_confidence_correct', 0)} |
| High-confidence and incorrect | {counts.get('high_confidence_incorrect', 0)} |
| Lower-confidence and correct | {counts.get('lower_confidence_correct', 0)} |
| Lower-confidence and incorrect | {counts.get('lower_confidence_incorrect', 0)} |

High-confidence errors: {len(high_conf_errors)}

High-confidence false negatives (confidently predicted non-hallucination at
the standalone 0.50 threshold): {len(high_conf_false_negatives)}

Hallucinations routed from Stage 1 to Stage 2 at the actual cascade threshold:
{len(escalated_hallucinations)}

## Important interpretation

The cascade's Stage 1 does not certify a low B8 score as safe. It escalates
those answers to Stage 2. Thus, hallucinations routed to Stage 2 are not
false-safe certifications. The false-safe certification count is not applicable
to this router design; the analysis instead reports high-confidence Stage-1
errors and escalated hallucinations.
"""
    (OUT / "E1_report.md").write_text(report_text, encoding="utf-8")

    print("E1 completed.")
    print(json.dumps(summary, indent=2))
    print(f"Outputs: {OUT}")


if __name__ == "__main__":
    main()
