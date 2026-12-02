#!/usr/bin/env python
"""
D1-D3: empirical two-stage hallucination-detection cascade.

Routing:
  1. B8 Gradient Boosting score >= C5 tau -> flag immediately (high risk).
  2. B8 score < C5 tau -> run SelfCheck-NLI (stage 2).
  3. SelfCheck-NLI score >= C4 tau -> flag; otherwise accept.

The C4/C5 thresholds are reused unchanged from their saved results.csv files.
This is an empirical cascade evaluation, not a new formal conformal guarantee:
C4's threshold was calibrated on the full calibration partition, not only on
the subset routed to stage 2. The script reports measured cascade recall on
the evaluation partition so that this limitation is explicit.

Run from the repository root:
    python scripts/run_cascade_d1_d3.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.splits import make_splits  # noqa: E402
from scripts.run_calibration import (  # noqa: E402
    FRACTIONS,
    SEED,
    load_frame,
    split_and_score,
)


def read_saved_threshold(csv_path: Path, score_name: str, target: float) -> float:
    """Read the existing all-domain threshold for one detector and target."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing calibration results: {csv_path}")

    table = pd.read_csv(csv_path)
    required = {"score", "evaluate_on", "target_recall", "tau"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    rows = table[
        (table["score"] == score_name)
        & (table["evaluate_on"] == "all")
        & np.isclose(table["target_recall"].astype(float), target)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected exactly one {score_name}/{target:.0%}/all threshold "
            f"in {csv_path}; found {len(rows)}."
        )
    return float(rows.iloc[0]["tau"])


def binary_metrics(labels: np.ndarray, flagged: np.ndarray) -> dict:
    """Compute detection metrics where label 1 means hallucinated."""
    y = np.asarray(labels, dtype=int)
    pred = np.asarray(flagged, dtype=bool)
    positives = y == 1
    accepted = ~pred
    tp = int(np.sum(pred & positives))
    n_flagged = int(pred.sum())
    n_accepted = int(accepted.sum())

    return {
        "n": int(len(y)),
        "n_hallucinated": int(positives.sum()),
        "n_flagged": n_flagged,
        "n_accepted": n_accepted,
        "true_positives": tp,
        "recall": float(tp / positives.sum()) if positives.any() else float("nan"),
        "flag_rate": float(pred.mean()) if len(pred) else float("nan"),
        "precision": float(tp / n_flagged) if n_flagged else float("nan"),
        "accepted_hallucination_rate": (
            float(y[accepted].mean()) if n_accepted else float("nan")
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "cascade")
    parser.add_argument(
        "--extra-samples-per-stage2-call",
        type=int,
        default=15,
        help="Number of extra LLM generations used by SelfCheck-NLI per routed answer.",
    )
    args = parser.parse_args()

    if not 0 < args.target_recall < 1:
        raise ValueError("--target-recall must be between 0 and 1.")
    if args.extra_samples_per_stage2_call < 0:
        raise ValueError("--extra-samples-per-stage2-call cannot be negative.")

    # Reuse the exact saved C5 and C4 thresholds; do not recalculate them.
    tau_b8 = read_saved_threshold(
        ROOT / "data" / "c5" / "results.csv",
        "b8_gradient_boosting",
        args.target_recall,
    )
    tau_selfcheck = read_saved_threshold(
        ROOT / "data" / "c4" / "results.csv",
        "selfcheck_nli",
        args.target_recall,
    )

    print("[1/5] Loading the same labelled detector inputs used by Block C...")
    frame, feature_names = load_frame()

    print("[2/5] Recreating the seed-42 grouped fit/calibrate/eval split...")
    grouped, split_info = make_splits(
        frame,
        FRACTIONS,
        seed=SEED,
        near_dup=True,
        sim_threshold=0.9,
    )
    grouped = grouped.drop(columns="split")

    print("[3/5] Fitting B8 on fit rows and scoring calibrate/eval rows...")
    held = split_and_score(grouped, SEED, feature_names)
    cal = held[held["split"] == "calibrate"].copy()
    ev = held[held["split"] == "eval"].copy()

    if cal.empty or ev.empty:
        raise RuntimeError("Calibration or evaluation partition is empty.")
    if ev[["b8_gradient_boosting", "selfcheck_nli", "hallucinated"]].isna().any().any():
        raise ValueError("Missing B8/SelfCheck/label values in evaluation rows.")

    print("[4/5] Applying the saved thresholds and routing the evaluation rows...")
    y = ev["hallucinated"].to_numpy(dtype=int)
    b8_score = ev["b8_gradient_boosting"].to_numpy(dtype=float)
    selfcheck_score = ev["selfcheck_nli"].to_numpy(dtype=float)

    # A high B8 risk score is flagged immediately. Only lower-risk rows incur
    # the expensive SelfCheck-NLI stage.
    stage1_flag = b8_score >= tau_b8
    stage2_called = ~stage1_flag
    stage2_flag = np.zeros(len(ev), dtype=bool)
    stage2_flag[stage2_called] = (
        selfcheck_score[stage2_called] >= tau_selfcheck
    )
    cascade_flag = stage1_flag | stage2_flag

    b8_only = binary_metrics(y, stage1_flag)
    selfcheck_only = binary_metrics(y, selfcheck_score >= tau_selfcheck)
    cascade = binary_metrics(y, cascade_flag)
    stage2_conditional = binary_metrics(y[stage2_called], stage2_flag[stage2_called])

    n_eval = int(len(ev))
    n_stage2 = int(stage2_called.sum())
    samples_per_call = int(args.extra_samples_per_stage2_call)
    full_sampling_generations = n_eval * samples_per_call
    cascade_sampling_generations = n_stage2 * samples_per_call
    saved_generations = full_sampling_generations - cascade_sampling_generations
    generation_reduction = (
        1.0 - cascade_sampling_generations / full_sampling_generations
        if full_sampling_generations else float("nan")
    )

    per_answer = ev[
        ["uid", "subset", "hallucinated", "b8_gradient_boosting", "selfcheck_nli"]
    ].copy()
    per_answer["stage1_decision"] = np.where(
        stage1_flag, "flag_immediately", "escalate_to_selfcheck_nli"
    )
    per_answer["stage2_called"] = stage2_called
    per_answer["stage2_flagged"] = stage2_flag
    per_answer["cascade_flagged"] = cascade_flag

    summary_rows = [
        {
            "system": "B8_only",
            **b8_only,
            "stage2_calls": 0,
            "extra_llm_generations": 0,
        },
        {
            "system": "SelfCheck_NLI_only",
            **selfcheck_only,
            "stage2_calls": n_eval,
            "extra_llm_generations": full_sampling_generations,
        },
        {
            "system": "cascade_B8_then_SelfCheck",
            **cascade,
            "stage2_calls": n_stage2,
            "extra_llm_generations": cascade_sampling_generations,
        },
    ]

    cost = {
        "n_evaluation_answers": n_eval,
        "b8_classifier_evaluations": n_eval,
        "stage2_selfcheck_calls": n_stage2,
        "stage2_escalation_rate": float(n_stage2 / n_eval),
        "extra_samples_per_selfcheck_call": samples_per_call,
        "always_on_selfcheck_extra_generations": full_sampling_generations,
        "cascade_extra_generations": cascade_sampling_generations,
        "extra_generations_saved": saved_generations,
        "extra_generation_reduction_fraction": generation_reduction,
        "note": (
            "Counts incremental LLM sample generations only. It does not "
            "claim wall-clock or monetary savings; those require measured "
            "runtime/hardware or a stated price per token."
        ),
    }

    report = {
        "experiment": "D1-D3 empirical cascade",
        "seed": SEED,
        "split": {
            "fit_calibrate_eval_fractions": list(FRACTIONS),
            "n_calibrate": int(len(cal)),
            "n_eval": n_eval,
            "grouping": split_info,
        },
        "thresholds_reused": {
            "b8_gradient_boosting_c5_tau": tau_b8,
            "selfcheck_nli_c4_tau": tau_selfcheck,
            "target_recall": args.target_recall,
        },
        "evaluation": {
            "b8_only": b8_only,
            "selfcheck_nli_only": selfcheck_only,
            "cascade": cascade,
            "selfcheck_metrics_on_stage2_subset": stage2_conditional,
        },
        "cost": cost,
        "methodological_caveats": [
            "Labels are provisional NLI labels, not verified ground truth.",
            "Evaluation is on the calibration split, not the held-out test split.",
            "B8 is refit on the C3 fit partition, matching the C5 procedure; "
            "the separate B8 validation_predictions.parquet is not used.",
            "The saved C4 SelfCheck-NLI threshold was calibrated on the full "
            "calibration partition, not specifically on the Stage-2-routed "
            "subset. Cascade recall is therefore empirical; do not claim a "
            "formal conditional conformal guarantee from these two thresholds.",
            "Generation savings assume the 15 extra samples are generated "
            "on demand only for Stage-2-routed answers. Existing precomputed "
            "samples were generated offline for the research dataset.",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_answer.to_parquet(args.output_dir / "per_answer.parquet", index=False)
    pd.DataFrame(summary_rows).to_csv(args.output_dir / "summary.csv", index=False)
    pd.DataFrame([cost]).to_csv(args.output_dir / "cost_comparison.csv", index=False)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=True, default=str), encoding="utf-8"
    )

    md = [
        "# D1-D3: Cascade router, cost accounting, and cost reduction",
        "",
        f"- B8 threshold (C5): `{tau_b8:.8f}`",
        f"- SelfCheck-NLI threshold (C4): `{tau_selfcheck:.8f}`",
        f"- Evaluation answers: `{n_eval}`",
        "",
        "## Evaluation metrics",
        "",
        "| System | Recall | Flag rate | Precision | Accepted hallucination rate | Stage-2 calls | Extra generations |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        md.append(
            f"| {row['system']} | {row['recall']:.4f} | {row['flag_rate']:.4f} "
            f"| {row['precision']:.4f} | {row['accepted_hallucination_rate']:.4f} "
            f"| {row['stage2_calls']} | {row['extra_llm_generations']} |"
        )
    md += [
        "",
        "## Cost reduction",
        "",
        f"- Stage-2 escalation rate: `{cost['stage2_escalation_rate']:.4%}`",
        f"- Extra generations saved vs always-on SelfCheck-NLI: `{saved_generations:,}`",
        f"- Extra-generation reduction: `{generation_reduction:.4%}`",
        "",
        "## Interpretation and limitations",
        "",
        "- High B8 risk scores are flagged immediately; only lower-risk cases are escalated.",
        "- The cascade's measured recall is the empirical result to report for this split.",
        "- Labels are provisional and this is calibration-split evaluation, not held-out test performance.",
        "- The C4 threshold was not conditionally recalibrated on the routed subset; no formal cascade-level conformal guarantee is claimed.",
        "- Generation savings are estimated assuming 15 extra samples are generated on demand only for Stage-2 cases. The precomputed research samples were generated offline for all prompts.",
        "- Wall-clock and monetary savings are not reported because they have not been measured.",
        "",
    ]
    (args.output_dir / "D1_D3_report.md").write_text("\n".join(md), encoding="utf-8")

    print("\nD1-D3 results:")
    print(pd.DataFrame(summary_rows)[
        ["system", "recall", "flag_rate", "precision",
         "accepted_hallucination_rate", "stage2_calls", "extra_llm_generations"]
    ].round(4).to_string(index=False))
    print(f"\nStage-2 escalation rate: {cost['stage2_escalation_rate']:.2%}")
    print(f"Estimated extra-generation reduction: {generation_reduction:.2%}")
    print(f"\n[SUCCESS] Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
