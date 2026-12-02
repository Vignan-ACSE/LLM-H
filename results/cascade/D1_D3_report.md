# D1-D3: Cascade router, cost accounting, and cost reduction

- B8 threshold (C5): `0.34028956`
- SelfCheck-NLI threshold (C4): `0.32884711`
- Evaluation answers: `6366`

## Evaluation metrics

| System | Recall | Flag rate | Precision | Accepted hallucination rate | Stage-2 calls | Extra generations |
|---|---:|---:|---:|---:|---:|---:|
| B8_only | 0.9089 | 0.8900 | 0.8844 | 0.7171 | 0 | 0 |
| SelfCheck_NLI_only | 0.9039 | 0.8948 | 0.8748 | 0.7910 | 6366 | 95490 |
| cascade_B8_then_SelfCheck | 0.9917 | 0.9877 | 0.8694 | 0.5897 | 700 | 10500 |

## Cost reduction

- Stage-2 escalation rate: `10.9959%`
- Extra generations saved vs always-on SelfCheck-NLI: `84,990`
- Extra-generation reduction: `89.0041%`

## Interpretation and limitations

- High B8 risk scores are flagged immediately; only lower-risk cases are escalated.
- The cascade's measured recall is the empirical result to report for this split.
- Labels are provisional and this is calibration-split evaluation, not held-out test performance.
- The C4 threshold was not conditionally recalibrated on the routed subset; no formal cascade-level conformal guarantee is claimed.
- Generation savings are estimated assuming 15 extra samples are generated on demand only for Stage-2 cases. The precomputed research samples were generated offline for all prompts.
- Wall-clock and monetary savings are not reported because they have not been measured.
