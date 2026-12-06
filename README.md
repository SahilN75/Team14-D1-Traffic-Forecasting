# Team 14 - Card D1: Deep Learning Traffic Forecasting

## Quick start — safe checkpoint smoke test

From the repository root, run:

```powershell
python checkpoint_smoke.py
```

This loads the hash-verified retained GCN-GRU and CNN checkpoints and performs small validation and test-input inference only. It does **not** train models, load test labels, calculate test metrics, or modify checkpoints. See `T14_D1_Submission/reproducibility/d1_real_model_smoke.py` for the implementation.


## 1. Project Overview

This project investigates deep learning approaches for traffic-speed forecasting using the METR-LA dataset. It evaluates graph-based models, recurrent neural networks, attention mechanisms, statistical baselines and prediction fusion.

The objective is to forecast traffic conditions at three future horizons: 15, 30 and 60 minutes.

## 2. Dataset and Experimental Protocol

- Dataset: METR-LA
- Sensors: 207
- Sampling interval: 5 minutes
- Input history: 12 time steps (60 minutes)
- Forecast horizons: 3, 6 and 12 time steps (15, 30 and 60 minutes)
- Input features: normalized traffic speed and observation mask

### Official D1 split

| Partition | Issue times |
|---|---:|
| Training | 3,995 |
| Validation | 285 |
| Test | 571 |
| Total | 4,851 |

Split files are stored in the `split_ids/` directory. The partitions were checked for overlap and have zero overlapping issue IDs.

Normalization statistics are derived from training data. At the original submission freeze, the test partition was reserved and unscored. Its subsequent post-freeze evaluation is documented separately.

## 3. Models and Experiments

The project includes the following experiment families:

- Historical Average baseline
- ARIMA statistical forecasting baseline
- GCN-GRU
- Shared Sensor LSTM
- CNN
- Graph Attention
- Attention Ablation
- Integrated GAT-GCN-GRU
- Weighted prediction fusion

### 3.1 Shared Sensor LSTM

The LSTM uses shared weights to process each sensor independently. It receives a 12-step input sequence containing normalized traffic speed and an observation mask.

- Hidden dimension: 32
- Batch size: 16
- Optimizer: Adam
- Learning rate: 0.001
- Random seed: 22
- Early stopping patience: 5 epochs
- Maximum training duration: 30 minutes

### 3.2 Integrated GAT-GCN-GRU

This architecture combines dynamic graph attention with graph feature transformation and temporal modelling using a GRU.

Its main stages are:
1. Dynamic graph attention at each input time step.
2. Graph feature transformation using a linear layer and ReLU.
3. Temporal modelling using a GRU.
4. Prediction of traffic speed at three future horizons.

- Attention dimension: 16
- Graph feature dimension: 32
- GRU hidden dimension: 64
- Batch size: 32
- Optimizer: Adam
- Learning rate: 0.001
- Random seed: 22
- Maximum training duration: 30 minutes
- Early stopping patience: 5 epochs

## 4. Validation Results

The following results report validation Mean Absolute Error (MAE) in original traffic-speed units. Lower MAE indicates lower prediction error.

| Model | 15 min MAE | 30 min MAE | 60 min MAE |
|---|---:|---:|---:|
| GCN-GRU | 3.7748 | 4.1269 | 4.6517 |
| Controlled Shared LSTM | 2.9007 | 3.4469 | 4.1910 |
| Integrated GAT-GCN-GRU | 3.2064 | 3.6701 | 4.3367 |

These results are from validation-only evaluations. The controlled LSTM and integrated GAT-GCN-GRU checkpoints were evaluated without retraining.

### 4.1 Prediction Fusion

A separate validation-only experiment evaluated weighted fusion of the earlier GCN-GRU and shared LSTM checkpoints.

The fusion equation is:

`Y_fusion = alpha * Y_GCN-GRU + (1 - alpha) * Y_LSTM`

Five GCN-GRU weights were evaluated: 0.00, 0.25, 0.50, 0.75 and 1.00.

| Horizon | Best GCN-GRU weight | LSTM weight | MAE |
|---|---:|---:|---:|
| 15 min | 0.00 | 1.00 | 2.9673 |
| 30 min | 0.00 | 1.00 | 3.5170 |
| 60 min | 0.25 | 0.75 | 4.3098 |

The fusion weights were selected using validation results only. This sweep used the earlier checkpoint pair, not the newer controlled checkpoints.

The experiments were conducted under different conditions, so these results should not be interpreted as a fully controlled ranking across every model.

## 5. Repository Structure

- `data/` - Local dataset and graph assets.
- `split_ids/` - Training, validation and test issue IDs.
- `baseline_results/` - Baseline experiment outputs.
- `experiments_d1/` - Earlier experiment artifacts.
- `experiments_d1_controlled/` - Controlled model checkpoints, epoch logs and validation metrics.
- `experiments_d1_fusion_sweep/` - Fusion weight evaluation results.
- `d1_lstm_controlled.py` - Controlled LSTM training script.
- `d1_integrated_gat_gcngru.py` - Integrated GAT-GCN-GRU training script.
- `d1_eval_controlled_validation.py` - Validation evaluation script.
- `d1_fusion_weight_sweep.py` - Fusion weight evaluation script.
- `T14_D1_runlog_submission.csv` - Experiment run history.

## 6. Reproducibility

The controlled checkpoints and their experiment logs are retained in `experiments_d1_controlled/`.

Validation metric files are retained alongside the corresponding experiment artifacts. The fusion sweep results are stored in `experiments_d1_fusion_sweep/fusion_weight_validation_metrics.csv`.

The experiment run history is recorded in `T14_D1_runlog_submission.csv`. Historical records are preserved, including their `test_scored` status.

The METR-LA dataset and sensor graph assets must be obtained separately. They are not included in the repository freeze.

Expected local data assets:
- `data/metr-la.h5`
- `data/sensor_graph/adj_mx.pkl`

Do not rerun training scripts over existing checkpoints or experiment outputs. Use separate output paths when reproducing training.

## 7. Environment

The recorded experiment environment:

- Python: 3.12.7
- PyTorch: 2.11.0+cu128
- NumPy: 2.2.6
- h5py: 3.16.0
- Pandas: 2.3.3
- SciPy: 1.16.3
- psutil: 7.2.2
- statsmodels: 0.14.6

`requirements.txt` lists the dependencies used by the retained D1 scripts, including PyTorch, h5py and psutil. The original upstream DCRNN environment is reference material and is not the environment used for the reported PyTorch experiments.

## 8. Limitations

- Results in Sections 4 and 5 are validation results. Final test results are documented in the post-freeze evaluation artifacts.
- Historical experiments were conducted under different conditions.
- The fusion sweep used earlier GCN-GRU and shared LSTM checkpoints.
- The fusion sweep was validation-only inference; it did not train a new fusion model.
- Validation performance does not guarantee equivalent performance on unseen test data.

## 9. Test-Set Status

The test partition was kept unscored during the original submission freeze. A subsequent locked post-freeze evaluation was conducted using the frozen models and is documented separately. No model retraining or test-based model selection was performed.
