# Team 14 - Card D1: Deep Learning Traffic Forecasting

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

Normalization statistics are derived from training data. The test partition remains unscored and is reserved for final evaluation.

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

The existing `requirements.txt` belongs to the upstream DCRNN implementation and does not fully describe the dependencies of the newer PyTorch experiments.

## 8. Limitations

- Results reported in this README are validation results, not test results.
- Historical experiments were conducted under different conditions.
- The fusion sweep used earlier GCN-GRU and shared LSTM checkpoints.
- The fusion sweep was validation-only inference; it did not train a new fusion model.
- Validation performance does not guarantee equivalent performance on unseen test data.

## 9. Test-Set Status

The test partition remains unscored. Final model and experimental-condition choices must be locked and recorded before test-set evaluation.

No test-set performance claim is made in this README.
