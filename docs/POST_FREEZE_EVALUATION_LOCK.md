# Team 14 D1 — Post-Freeze Evaluation Lock

## Purpose and status
This is the post-freeze evaluation lock authorised by Professor Vineet Nair's email of 1 December 2026. It supplements, and does not replace, the original MODEL_SELECTION_LOCK.md.

Original freeze commit: a94866a2b8b1ecbebff074e842bbef981f804604
Original tag: T14_D1_freeze
A tag named freeze does not exist. No original tag or freeze commit is moved or recreated.

## Data and split
Dataset: METR-LA
Shape: 34,272 time steps x 207 sensors
Sampling: 5 minutes
Input history: 12 steps
Forecast horizons: 3, 6 and 12 steps (15, 30 and 60 minutes)

Split files:
- split_ids/train_ids.csv: 3,995 issue times
- split_ids/validation_ids.csv: 285 issue times
- split_ids/test_ids.csv: 571 issue times

Split summary digest: 4d64f0d63242cc5cc36085c66715e6055a5f787b2d6f21863e9cf61f8d967f30
Dataset SHA-256: 64784B76D6FB8EC9BFF4B6DECAFB354DA2BB37840468FDCCEE5044E511277C05
Train IDs SHA-256: 182468B890E83DF81E4CC0D7EE16BAE3D2E09E0CFB5DCB795B83DEB2870CB38B
Validation IDs SHA-256: 82EC77078204D8798E33464D4653D39839B43A1D99271F2FECA08A82FA293E4A
Test IDs SHA-256: 19C6B9BF25C7F2FC8CD7684C7F192DE9289190C597452948CD2A043991FA4CE5

The accepted convention is that forecast targets remain inside their assigned partition. Input histories may use already-observed rows from the preceding partition. The submitted Week 2 split files above are authoritative.

## Scoring and masks
A target is scored only when its observed speed is nonzero and positive.
The same valid-target mask is used for MAE, RMSE and positive-target MAPE.
Support is the count of observed positive sensor-target pairs for each horizon.
MAPE is the mean absolute percentage error over positive targets only.
No test result may be used for model, weight or protocol selection.

## Identified model states
R018 CPU CNN:
Path: experiments_d1_cpu/cnn2d_best.pt
SHA-256: 1FA2E5043AB9AAFE1E9208EC10127A8A035907AE84CE565FF31F1BEE93AF9385
Parameters: 2,675
Validation reproduced against existing record.

No-attention GCN-GRU:
Path: gcngru_best.pt
Recovered copy: T14_D1_Submission/post_freeze_evaluation/recovered_checkpoints/no_attention_gcngru_best.pt
SHA-256: 8009D6215A83C3DF24298FFFBD273972C81576640A3E4275BCF0F98D6E9A1C82
Parameters: 19,107
Validation reproduced against existing record. Original run attribution remains unknown; do not assign its timing to R001 or R014 without evidence.

R023 Shared Sensor LSTM:
Path: experiments_d1_controlled/lstm_seed22_best.pt
SHA-256: 2294DA423873C362D8DFE2DF60EFD5BF90A9159C60DA25A55F7D092EFA0D86F8
Seed: 22; best epoch: 23; parameters: 4,707.

R024 integrated GAT-GCN-GRU:
Path: experiments_d1_controlled/gat_gcngru/gat_gcngru_seed22_best.pt
SHA-256: 207DC22E4C8EF5A646A1D2F1F860EFD9C5C692F5CADC1F441553D14727699FD4
Parameters: 19,203.

## Classical baselines
Historical average:
- Fit statistics using observed training speeds only.
- Compute per-sensor weekday x 5-minute-slot averages.
- Use the per-sensor training mean where a slot has no observations.
- Predict using the target timestamp's weekday and time slot.
- The fit-only runtime was not recorded and remains unavailable.

ARIMA:
- Fit one ARIMA(2,0,1) with constant trend separately for each of 207 sensors.
- Fit data are the first 70% of the chronological series only.
- Missing speeds are zero; replace missing input values using per-sensor means computed from training observations only.
- After fitting, advance each sensor's state chronologically through observations available up to and including each issue time.
- Use append(..., refit=False); do not refit parameters during the state roll.
- Forecast 12 steps and score offsets 3, 6 and 12.
- If fitting fails or raises a convergence warning, use the historical-average prediction for that sensor.
- Record fit failures, convergence warnings, fallback sensor IDs, fit time, state-roll time and total elapsed time.
- R022 is the original validation bank. The authorised post-freeze test bank is a separate execution and must have a new run record and fresh output paths.

## Validation-only fusion correction
Fusion partners:
- No-attention GCN-GRU checkpoint listed above.
- R023 LSTM checkpoint listed above.

Selection criterion:
Minimum pooled MAE across all valid targets and all three horizons.
One global weight is selected across horizons.
Ties, if any, are resolved by choosing the weight closest to 0.5.

Five weights and pooled validation MAE:
- alpha_gcn=0.00, alpha_lstm=1.00: 3.5145523548
- alpha_gcn=0.25, alpha_lstm=0.75: 3.5410075188
- alpha_gcn=0.50, alpha_lstm=0.50: 3.6884109974
- alpha_gcn=0.75, alpha_lstm=0.25: 3.9092586040
- alpha_gcn=1.00, alpha_lstm=0.00: 4.1856126785

Selected global weight:
alpha_gcn=0.00; alpha_lstm=1.00.
This result is equivalent to the R023 LSTM alone and is not an ensemble improvement.
Validation issue count: 285.
The correction used no test IDs or targets and retrained no model.

## Existing validation results retained
Supports: 15 min = 54,737; 30 min = 54,639; 60 min = 55,130.

| System | Horizon | MAE | RMSE | Positive-target MAPE (%) | Support |
|---|---:|---:|---:|---:|---:|
| Historical average | 15 | 4.328600 | 8.119609 | 12.744450 | 54737 |
| Historical average | 30 | 4.363887 | 8.094405 | 12.768211 | 54639 |
| Historical average | 60 | 4.251661 | 7.977942 | 12.369361 | 55130 |
| ARIMA R022 | 15 | 3.107001 | 5.744813 | 8.656266 | 54737 |
| ARIMA R022 | 30 | 3.838054 | 6.974187 | 11.334996 | 54639 |
| ARIMA R022 | 60 | 4.884820 | 8.526436 | 14.674603 | 55130 |
| R018 CNN | 15 | 2.987266 | 5.904435 | 8.526460 | 54737 |
| R018 CNN | 30 | 3.507694 | 7.057650 | 10.477797 | 54639 |
| R018 CNN | 60 | 4.261687 | 8.493638 | 13.449761 | 55130 |
| No-attention GCN-GRU | 15 | 3.774797 | 6.747761 | 11.226027 | 54737 |
| No-attention GCN-GRU | 30 | 4.126872 | 7.471947 | 12.682947 | 54639 |
| No-attention GCN-GRU | 60 | 4.651701 | 8.606572 | 14.984118 | 55130 |
| R023 LSTM | 15 | 2.900725 | 5.866246 | 8.113309 | 54737 |
| R023 LSTM | 30 | 3.446914 | 7.071878 | 10.076207 | 54639 |
| R023 LSTM | 60 | 4.191040 | 8.610930 | 12.967004 | 55130 |
| R024 attention | 15 | 3.206424 | 6.061566 | 9.267655 | 54737 |
| R024 attention | 30 | 3.670137 | 7.066636 | 11.001953 | 54639 |
| R024 attention | 60 | 4.336728 | 8.469984 | 13.900193 | 55130 |

## Prior post-freeze test result disclosure
An R023-only test evaluation was already run on 22 November 2026 and saved to:
- experiments_d1_controlled/lstm_seed22_test_metrics_postfreeze_20261122.csv
- experiments_d1_controlled/lstm_seed22_test_metadata_postfreeze_20261122.txt

It must be disclosed as an earlier post-freeze evaluation. Do not overwrite or silently repeat it. Reuse and clearly identify this existing result in the final accounting. Any authorised final evaluation must separately identify exactly which systems were newly scored and which existing results were reused.

## Authorised evaluation scope
Subject to this committed lock and the professor's instruction, the authorised post-freeze evaluation covers:
- No-attention GCN-GRU
- R023 LSTM
- R018 CNN
- Historical average
- New ARIMA bank using the fixed protocol above
- R024 integrated attention
- Corrected fusion using the selected global weight

Save predictions, masks, issue IDs, horizons and supports to new output paths. Do not overwrite validation outputs or the original freeze artifacts. Do not retrain neural models. Do not select or tune anything on test results.

## Environment
Python 3.12.7
PyTorch 2.11.0+cu128
NumPy 2.2.6
h5py 3.16.0
Pandas 2.3.3
SciPy 1.16.3
Windows 11; NVIDIA RTX 4050 6 GB; 16 GB RAM; Intel Core i7-13620H.
PyTorch thread count used in corrected fusion: 10.

## Commit record
This document must be committed before any authorised final test evaluation.
Evaluation-lock commit: captured in the separate post-freeze evaluation record; see the commit adding this document.

## Graph construction and sensor ordering
The METR-LA graph uses data/sensor_graph/distances_la_2012.csv and the ordered sensor IDs in data/sensor_graph/graph_sensor_ids.txt. The graph-generation implementation is scripts/gen_adj_mx.py.

For each recorded directed sensor pair, the Gaussian kernel is:
A(i,j) = exp(-(d(i,j)/sigma)^2)
where sigma is the standard deviation of finite recorded distances. Entries below normalized_k=0.1 are set to zero. The generator does not symmetrise the adjacency; its optional maximum-with-transpose operation is commented out.

The saved adjacency data/sensor_graph/adj_mx.pkl has SHA-256:
A35687C6E15AA228DC45027B0ED2A0EA0F4EC78F573DEB992C595092D12F61B3

It is 207 x 207, with 1,722 nonzero entries: 1,515 off-diagonal entries and 207 nonzero diagonal entries. Thus, self-loops are present in the saved matrix. The matrix is not symmetric.

The 207 graph sensor IDs match the METR-LA HDF5 column order exactly. The adjacency index therefore maps directly to the corresponding sensor column.

The saved adjacency contains Gaussian weights after thresholding; it is not itself row-normalised. The upstream DCRNN utility supports row-normalised random-walk matrices and a symmetrised scaled-Laplacian construction, depending on filter_type. These are downstream transformations and must not be described as changes to the saved adjacency. The exact transformation used by each project model should be stated according to its implementation.

## Adjacency use in the project PyTorch models
The custom PyTorch GCN-GRU and fusion implementations row-normalise the saved weighted adjacency:
A_norm(i,j) = A(i,j) / max(sum_j A(i,j), 1e-8).

The integrated R024 attention implementation uses the same row-normalised adjacency and a separate binary connectivity mask defined by A_raw > 0. Attention is restricted to the retained graph connections. The saved diagonal self-loops are therefore included in the connectivity mask.

These are the transformations used by the project PyTorch models. They are distinct from the optional upstream TensorFlow DCRNN random-walk and scaled-Laplacian utilities.

