# Team 14 D1 — Run-log reconciliation notes
Date: 2026-12-02

## Authoritative run log
T14_D1_runlog_final_20261202.csv is the reconciled 20-row log.
The older T14_D1_Submission/T14_D1_runlog.csv is retained unchanged as the earlier 17-row archived version ending at R022.

## Unresolved historical records
R006–R012 are absent from retained run records. Their components, conditions, dates, and timings cannot be established. The interrupted run cannot be mapped confidently to a specific missing ID. No details have been invented.

## Historical timing
Original 17-row log:
- Recorded elapsed: 7,566.9461 seconds
- Partial CPU: 11,550.486 seconds

R022 is included once in those totals. Its 5,299.58 seconds already includes 613.50 seconds of ARIMA fitting and 4,684.61 seconds of state rolling/forecasting.

R015–R017 were GPU runs outside the approved card. Their recorded times remain included in historical resource accounting.

## Separate post-freeze work
R027: 14,472.9 seconds elapsed on 2026-12-02. This is separate from the original 17-row subtotal. It records the locked test evaluation of seven systems; CPU time was not recorded.

The historical elapsed subtotal plus R027 is 22,039.8461 seconds. This is a recorded subtotal, not a complete project-time total.

Smoke test: 1.65 seconds, recorded separately. It used small samples and unscored test-shaped inputs; no test metrics were computed.

## Unmeasured or unavailable timing
- Dataset acquisition/download: no retained timing.
- Preprocessing: timing script exists, but no measured output was retained.
- Historical-average fit-only cost: unavailable.
- R027 CPU time: unavailable.
- Other standalone inference and preprocessing timings: not separately recorded.
- R025 historical five-weight fusion sweep: exact date and runtime unavailable.
- R026 corrected fusion: exact date and runtime unavailable in its metadata; validation only, no test IDs/targets loaded, no retraining. Selected weights are GCN=0 and LSTM=1, so the result equals the LSTM and provides no ensemble gain.

## Protocol qualifications
R005's historical per-issue-refitting protocol cannot be independently verified from retained artifacts.
R002's elapsed-time source is unknown.
R022 is the measured 207-sensor ARIMA validation bank. R027 includes the later locked test evaluation; its elapsed time is already included in R027 and must not be added again separately.
