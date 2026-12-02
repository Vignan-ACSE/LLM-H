#!/usr/bin/env python
"""
D1-D3: two-stage hallucination-detection cascade with matched-recall tuning.

Thresholds are selected using calibration rows only. All reported operating
metrics are then measured on the separate evaluation rows.

This is empirical threshold tuning, NOT a formal cascade-level conformal
guarantee. Labels remain provisional NLI labels.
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
from scripts.run_calibration import FRACTIONS, SEED, load_frame, split_and_score  # noqa: E402


def binary_metrics(labels: np.ndarray, flagged: np.ndarray) -> dict:
    y = np.asarray(labels, dtype=int)
    pred = np.asarray(flagged, dtype=bool)
    positive = y == 1
    accepted = ~pred
    tp = int(np.sum(pred & positive))
    n_flagged = int(pred.sum())
    n_accepted = int(accepted.sum())
    return {
        "n": int(len(y)),
        "n_hallucinated": int(positive.sum()),
        "n_flagged": n_flagged,
        "n_accepted": n_accepted,
        "true_positives": tp,
        "recall": float(tp / positive.sum()) if positive.any() else float("nan"),
        "flag_rate": float(pred.mean()) if len(pred) else float("nan"),
        "precision": float(tp / n_flagged) if n_flagged else float("nan"),
        "accepted_hallucination_rate": (
            float(y[accepted].mean()) if n_accepted else float("nan")
        ),
    }


def empirical_threshold(scores: np.ndarray, labels: np.ndarray, target: float) -> float:
    """Lowest positive-class score threshold achieving target recall on calibration."""
    positive_scores = np.asarray(scores, dtype=float)[np.asarray(labels) == 1]
    positive_scores = positive_scores[np.isfinite(positive_scores)]
    if len(positive_scores) == 0:
        raise ValueError("No positive calibration examples available.")
    # >= threshold flags at least the requested fraction of calibration positives.
    index = int(np.floor((1.0 - target) * len(positive_scores)))
    index = min(max(index, 0), len(positive_scores) - 1)
    return float(np.sort(positive_scores)[index])


def tune_cascade(
    b8: np.ndarray,
    selfcheck: np.ndarray,
    labels: np.ndarray,
    target: float,
    max_flag_rate: float,
    candidate_count: int = 201,
) -> tuple[float, float, dict]:
    """
    Select B8 and SelfCheck thresholds on calibration data.

    B8 scores >= tau1 are flagged immediately. All other rows are escalated.
    Among escalated calibration positives, tau2 is chosen to capture the
    additional positives needed to meet the calibration recall target.
    Objective: minimize the number of stage-2 calls.
    """
    b8 = np.asarray(b8, dtype=float)
    sc = np.asarray(selfcheck, dtype=float)
    y = np.asarray(labels, dtype=int)
    positives = y == 1
    n_pos = int(positives.sum())
    if n_pos == 0:
        raise ValueError("No positive calibration examples for cascade tuning.")

    required_tp = int(np.ceil(target * n_pos))
    quantiles = np.linspace(0.0, 1.0, candidate_count)
    candidates = np.unique(np.quantile(b8, quantiles))
    candidates = np.concatenate(([-np.inf], candidates, [np.inf]))

    best = None
    for tau1 in candidates:
        first_flag = b8 >= tau1
        routed = ~first_flag
        first_tp = int(np.sum(first_flag & positives))
        needed = max(0, required_tp - first_tp)

        if needed == 0:
            # B8 alone reaches the calibration target; no stage 2 is required.
            tau2 = float("inf")
            calls = 0
            final_flag = first_flag
        else:
            routed_positive_scores = sc[routed & positives]
            if len(routed_positive_scores) < needed:
                continue
            # kth-highest routed positive score gives the required added TPs.
            tau2 = float(np.sort(routed_positive_scores)[::-1][needed - 1])
            calls = int(routed.sum())
            final_flag = first_flag | (routed & (sc >= tau2))

        cal_recall = float(np.sum(final_flag & positives) / n_pos)
        cal_flag_rate = float(final_flag.mean())
        # Prevent the trivial "flag everything" solution. The cascade must
        # not flag a larger fraction than the better single-detector baseline.
        if cal_recall + 1e-12 < target or cal_flag_rate > max_flag_rate + 1e-12:
            continue
        candidate = {
            "tau_b8": float(tau1),
            "tau_selfcheck": float(tau2),
            "stage2_calls": calls,
            "stage2_call_rate": float(calls / len(y)),
            "calibration_recall": cal_recall,
            "calibration_flag_rate": cal_flag_rate,
            "max_allowed_flag_rate": float(max_flag_rate),
        }
        # Minimize Stage-2 calls, then minimize false-positive burden.
        if best is None or (
            calls, cal_flag_rate, -cal_recall
        ) < (
            best["stage2_calls"], best["calibration_flag_rate"],
            -best["calibration_recall"]
        ):
            best = candidate

    if best is None:
        raise RuntimeError("Could not find a feasible cascade threshold pair.")
    return best["tau_b8"], best["tau_selfcheck"], best


def evaluate_operating_point(cal: pd.DataFrame, ev: pd.DataFrame, target: float):
    cal_y = cal["hallucinated"].to_numpy(dtype=int)
    cal_b8 = cal["b8_gradient_boosting"].to_numpy(dtype=float)
    cal_sc = cal["selfcheck_nli"].to_numpy(dtype=float)

    ev_y = ev["hallucinated"].to_numpy(dtype=int)
    ev_b8 = ev["b8_gradient_boosting"].to_numpy(dtype=float)
    ev_sc = ev["selfcheck_nli"].to_numpy(dtype=float)

    tau_b8 = empirical_threshold(cal_b8, cal_y, target)
    tau_sc = empirical_threshold(cal_sc, cal_y, target)
    baseline_b8_flag_rate = float((cal_b8 >= tau_b8).mean())
    baseline_sc_flag_rate = float((cal_sc >= tau_sc).mean())
    flag_rate_cap = min(baseline_b8_flag_rate, baseline_sc_flag_rate)
    tau_cascade_b8, tau_cascade_sc, tuning = tune_cascade(
        cal_b8, cal_sc, cal_y, target, max_flag_rate=flag_rate_cap
    )

    b8_flag = ev_b8 >= tau_b8
    sc_flag = ev_sc >= tau_sc
    cascade_stage1 = ev_b8 >= tau_cascade_b8
    cascade_called = ~cascade_stage1
    cascade_flag = cascade_stage1 | (
        cascade_called & (ev_sc >= tau_cascade_sc)
    )

    n_eval = len(ev)
    samples_per_call = 15
    full_generations = n_eval * samples_per_call
    cascade_calls = int(cascade_called.sum())
    cascade_generations = cascade_calls * samples_per_call

    rows = []
    for name, flags, calls, generations in [
        ("B8_only", b8_flag, 0, 0),
        ("SelfCheck_NLI_only", sc_flag, n_eval, full_generations),
        ("cascade_B8_then_SelfCheck", cascade_flag, cascade_calls, cascade_generations),
    ]:
        metrics = binary_metrics(ev_y, flags)
        rows.append({
            "target_recall": target,
            "system": name,
            **metrics,
            "stage2_calls": calls,
            "stage2_call_rate": calls / n_eval,
            "extra_llm_generations": generations,
            "generation_reduction_vs_always_on": (
                1.0 - generations / full_generations if full_generations else 0.0
            ),
            "meets_target_on_eval": bool(metrics["recall"] >= target),
        })

    details = {
        "target_recall": target,
        "baseline_thresholds": {
            "b8": tau_b8,
            "selfcheck_nli": tau_sc,
        },
        "calibration_baseline_flag_rate_cap": flag_rate_cap,
        "cascade_thresholds": {
            "b8": tau_cascade_b8,
            "selfcheck_nli": tau_cascade_sc,
        },
        "cascade_calibration_tuning": tuning,
        "evaluation": {row["system"]: row for row in rows},
    }
    return rows, details, cascade_stage1, cascade_called, cascade_flag


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", type=float, default=[0.90, 0.95])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "cascade")
    parser.add_argument("--extra-samples-per-stage2-call", type=int, default=15)
    args = parser.parse_args()

    if any(not 0 < t < 1 for t in args.targets):
        raise ValueError("Every target recall must be between 0 and 1.")
    if args.extra_samples_per_stage2_call < 0:
        raise ValueError("--extra-samples-per-stage2-call cannot be negative.")

    print("[1/5] Loading detector inputs...")
    frame, feature_names = load_frame()

    print("[2/5] Recreating seed-42 grouped fit/calibrate/eval split...")
    grouped, split_info = make_splits(
        frame, FRACTIONS, seed=SEED, near_dup=True, sim_threshold=0.9
    )
    grouped = grouped.drop(columns="split")

    print("[3/5] Fitting B8 on fit rows and scoring calibration/evaluation rows...")
    held = split_and_score(grouped, SEED, feature_names)
    cal = held[held["split"] == "calibrate"].copy()
    ev = held[held["split"] == "eval"].copy()
    if cal.empty or ev.empty:
        raise RuntimeError("Calibration or evaluation partition is empty.")
    required = ["b8_gradient_boosting", "selfcheck_nli", "hallucinated"]
    if cal[required].isna().any().any() or ev[required].isna().any().any():
        raise ValueError("Missing scores or labels in calibration/evaluation rows.")

    print("[4/5] Tuning on calibration rows and evaluating on held-out eval rows...")
    all_rows = []
    details = []
    primary_artifacts = None
    for target in args.targets:
        rows, detail, s1, called, cascade_flag = evaluate_operating_point(cal, ev, target)
        # Honour the CLI cost assumption consistently.
        for row in rows:
            row["extra_llm_generations"] = (
                row["stage2_calls"] * args.extra_samples_per_stage2_call
            )
            full = len(ev) * args.extra_samples_per_stage2_call
            row["generation_reduction_vs_always_on"] = (
                1.0 - row["extra_llm_generations"] / full if full else 0.0
            )
        all_rows.extend(rows)
        details.append(detail)
        if np.isclose(target, 0.90):
            primary_artifacts = (s1, called, cascade_flag, detail)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(all_rows)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    (args.output_dir / "report.json").write_text(
        json.dumps({
            "experiment": "D1-D3 matched-recall empirical cascade",
            "seed": SEED,
            "split": {
                "fit_calibrate_eval_fractions": list(FRACTIONS),
                "n_calibrate": int(len(cal)),
                "n_eval": int(len(ev)),
                "grouping": split_info,
            },
            "targets": details,
            "cost_model": {
                "unit": "incremental LLM generations",
                "extra_samples_per_stage2_call": args.extra_samples_per_stage2_call,
                "does_not_include": ["B8 compute time", "wall-clock latency", "monetary cost"],
            },
            "methodological_caveats": [
                "Thresholds are empirically selected on the calibration partition; this optimization is not a formal conformal guarantee.",
                "Evaluation metrics are measured on the separate evaluation partition; target recall is not guaranteed to be achieved there.",
                "Labels are provisional NLI-derived labels, not verified ground truth.",
                "Evaluation is within the calibration dataset workflow, not on the untouched held-out test split.",
                "B8 is refit on the fit partition, matching the Block C scoring procedure.",
                "Generation savings assume extra samples are generated on demand only for escalated answers; research samples were precomputed offline.",
                "Only incremental LLM generations are counted; wall-clock and monetary savings have not been measured.",
            ],
        }, indent=2, allow_nan=True, default=str),
        encoding="utf-8",
    )

    if primary_artifacts is not None:
        stage1, called, cascade_flag, detail = primary_artifacts
        per_answer = ev[[
            "uid", "subset", "hallucinated",
            "b8_gradient_boosting", "selfcheck_nli"
        ]].copy()
        per_answer["stage1_decision"] = np.where(
            stage1, "flag_immediately", "escalate_to_selfcheck_nli"
        )
        per_answer["stage2_called"] = called
        per_answer["cascade_flagged"] = cascade_flag
        per_answer.to_parquet(args.output_dir / "per_answer.parquet", index=False)

    # Human-readable report
    report_lines = [
        "# D1-D3: Matched-recall cascade and cost accounting",
        "",
        "Thresholds are selected on calibration rows only; metrics below are evaluated on separate evaluation rows.",
        "",
        "## Evaluation results",
        "",
        "| Target | System | Eval recall | Flag rate | Precision | Stage-2 calls | Extra generations | Reduction vs always-on | Meets target? |",
        "|---:|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in all_rows:
        report_lines.append(
            f"| {row['target_recall']:.0%} | {row['system']} | {row['recall']:.4f} "
            f"| {row['flag_rate']:.4f} | {row['precision']:.4f} "
            f"| {row['stage2_calls']} | {row['extra_llm_generations']} "
            f"| {row['generation_reduction_vs_always_on']:.2%} "
            f"| {'Yes' if row['meets_target_on_eval'] else 'No'} |"
        )
    report_lines += [
        "",
        "## Method and limitations",
        "",
        "- D1: B8 flags high-risk answers immediately; lower-scoring answers are escalated to SelfCheck-NLI.",
        "- D2: cost is measured as incremental LLM generations, using the configured number of extra samples per Stage-2 call.",
        "- D3: each system's threshold is selected using calibration positives; cascade thresholds are jointly selected to minimize Stage-2 calls while meeting the empirical calibration recall target and keeping its calibration flag rate no higher than the better single-detector baseline.",
        "- A target selected on calibration data may not be met on evaluation data; report the measured evaluation recall, not the target as an achieved result.",
        "- This empirical threshold optimization does not provide a formal cascade-level conformal guarantee.",
        "- Labels are provisional NLI-derived labels, not verified ground truth.",
        "- The evaluation partition is separate from threshold selection, but it is still within the calibration dataset workflow; the untouched test split has not been evaluated.",
        "- Generation reduction is an estimate of incremental sampling generations, not measured latency or monetary savings.",
        "",
    ]
    (args.output_dir / "D1_D3_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print("\nD1-D3 evaluation results:")
    print(summary[[
        "target_recall", "system", "recall", "flag_rate", "precision",
        "stage2_calls", "extra_llm_generations",
        "generation_reduction_vs_always_on", "meets_target_on_eval"
    ]].round(4).to_string(index=False))
    print(f"\n[SUCCESS] Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
