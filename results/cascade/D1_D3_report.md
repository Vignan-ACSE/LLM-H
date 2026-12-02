# D1-D3: Matched-recall cascade and cost accounting

Thresholds are selected on calibration rows only; metrics below are evaluated on separate evaluation rows.

## Evaluation results

| Target | System | Eval recall | Flag rate | Precision | Stage-2 calls | Extra generations | Reduction vs always-on | Meets target? |
|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| 90% | B8_only | 0.9086 | 0.8897 | 0.8844 | 0 | 0 | 100.00% | Yes |
| 90% | SelfCheck_NLI_only | 0.9037 | 0.8943 | 0.8751 | 6366 | 95490 | 0.00% | Yes |
| 90% | cascade_B8_then_SelfCheck | 0.9084 | 0.8889 | 0.8850 | 720 | 10800 | 88.69% | Yes |
| 95% | B8_only | 0.9534 | 0.9408 | 0.8776 | 0 | 0 | 100.00% | Yes |
| 95% | SelfCheck_NLI_only | 0.9534 | 0.9475 | 0.8714 | 6366 | 95490 | 0.00% | Yes |
| 95% | cascade_B8_then_SelfCheck | 0.9543 | 0.9416 | 0.8777 | 383 | 5745 | 93.98% | Yes |

## Method and limitations

- D1: B8 flags high-risk answers immediately; lower-scoring answers are escalated to SelfCheck-NLI.
- D2: cost is measured as incremental LLM generations, using the configured number of extra samples per Stage-2 call.
- D3: each system's threshold is selected using calibration positives; cascade thresholds are jointly selected to minimize Stage-2 calls while meeting the empirical calibration recall target and keeping its calibration flag rate no higher than the better single-detector baseline.
- A target selected on calibration data may not be met on evaluation data; report the measured evaluation recall, not the target as an achieved result.
- This empirical threshold optimization does not provide a formal cascade-level conformal guarantee.
- Labels are provisional NLI-derived labels, not verified ground truth.
- The evaluation partition is separate from threshold selection, but it is still within the calibration dataset workflow; the untouched test split has not been evaluated.
- Generation reduction is an estimate of incremental sampling generations, not measured latency or monetary savings.
