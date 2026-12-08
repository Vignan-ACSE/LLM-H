#!/usr/bin/env python
"""D6: B8 probability calibration diagnostics.

Important: the current cascade per-answer artifact contains evaluation rows and
hard routing decisions, but not a calibrated final-cascade probability. This
script therefore evaluates the B8 Gradient Boosting probability output on its
saved B8 validation set. It does NOT claim cascade-level calibration.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "b8" / "validation_predictions.parquet"
OUT = ROOT / "results" / "d6"
N_BINS = 10


def expected_calibration_error(y_true, prob, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    for i in range(n_bins):
        # Include p=1.0 in the final bin.
        if i == n_bins - 1:
            mask = (prob >= edges[i]) & (prob <= edges[i + 1])
        else:
            mask = (prob >= edges[i]) & (prob < edges[i + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        mean_conf = float(prob[mask].mean())
        observed = float(y_true[mask].mean())
        ece += (count / len(y_true)) * abs(mean_conf - observed)
        rows.append({
            "bin": i + 1,
            "lower": float(edges[i]),
            "upper": float(edges[i + 1]),
            "count": count,
            "mean_predicted_probability": mean_conf,
            "observed_positive_fraction": observed,
            "absolute_gap": abs(mean_conf - observed),
        })
    return float(ece), pd.DataFrame(rows)


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input: {INPUT}")
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT)
    required = {"y_true", "gradient_boosting_probability"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {INPUT}: {sorted(missing)}")

    df = df[["y_true", "gradient_boosting_probability"]].copy()
    df["y_true"] = pd.to_numeric(df["y_true"], errors="coerce")
    df["probability"] = pd.to_numeric(
        df["gradient_boosting_probability"], errors="coerce"
    )
    df = df.dropna(subset=["y_true", "probability"])
    df = df[df["y_true"].isin([0, 1])]
    df = df[np.isfinite(df["probability"])]
    if df.empty:
        raise ValueError("No valid labelled predictions found.")
    if not df["probability"].between(0, 1).all():
        raise ValueError(
            "Gradient Boosting scores are outside [0,1]; cannot treat them as probabilities."
        )

    y = df["y_true"].astype(int).to_numpy()
    p = df["probability"].astype(float).to_numpy()
    ece, bins = expected_calibration_error(y, p, N_BINS)
    brier = float(brier_score_loss(y, p))
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    ll = float(log_loss(y, clipped, labels=[0, 1]))

    # sklearn reliability curve for a standard plot.
    frac_pos, mean_pred = calibration_curve(
        y, p, n_bins=N_BINS, strategy="uniform"
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.plot(mean_pred, frac_pos, marker="o", label="B8 Gradient Boosting")
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed hallucination fraction",
        title="D6: B8 validation-set reliability diagram",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "d6_b8_reliability.png", dpi=160)
    plt.close(fig)

    bins.to_csv(OUT / "d6_reliability_bins.csv", index=False)
    metrics = {
        "experiment": "D6 B8 probability calibration diagnostic",
        "evaluated_component": "B8 Gradient Boosting only",
        "n": int(len(y)),
        "positive_fraction": float(y.mean()),
        "ece_10_bins": ece,
        "brier_score": brier,
        "log_loss": ll,
        "n_bins": N_BINS,
        "label_method": "provisional NLI-derived labels",
        "is_final_cascade_calibration": False,
        "limitation": (
            "The available per_answer cascade artifact contains hard decisions "
            "and raw detector scores, not a held-out calibrated final-cascade "
            "probability. This result must not be reported as final-cascade ECE."
        ),
    }
    (OUT / "d6_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    report = f"""# D6: Calibration diagnostics

## Results

- Evaluated component: B8 Gradient Boosting probability output
- Validation rows: {len(y)}
- Provisional positive-label fraction: {y.mean():.4f}
- Expected calibration error (10 equal-width bins): {ece:.6f}
- Brier score: {brier:.6f}
- Log loss: {ll:.6f}

## Interpretation and limitation

The reliability diagram and metrics describe the saved B8 validation probabilities.
They do **not** establish calibration of the complete two-stage cascade.

The available cascade `per_answer.parquet` contains final binary decisions,
Stage-1 routing decisions, and detector scores. It does not contain a calibrated
probability for the final cascade decision. Fitting a calibrator on the same
evaluation rows would leak evaluation labels and produce an invalid estimate.

The labels are provisional NLI-derived labels, not verified ground truth.
A genuine cascade-level D6 requires out-of-sample final-cascade scores or
probabilities on a separate calibration partition and a separate evaluation
partition.
"""
    (OUT / "D6_report.md").write_text(report, encoding="utf-8")

    print("D6 completed.")
    print(f"Rows: {len(y)}")
    print(f"ECE (10 bins): {ece:.6f}")
    print(f"Brier score: {brier:.6f}")
    print(f"Log loss: {ll:.6f}")
    print(f"Outputs: {OUT}")
    print("NOTE: This is B8-only calibration, not final-cascade calibration.")


if __name__ == "__main__":
    main()
