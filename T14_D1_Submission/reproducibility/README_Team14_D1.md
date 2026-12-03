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

Normalization statistics are derived from training data. The test partition was kept separate from training and validation.
The final locked evaluation (R027) was completed on 2 December 2026,
after model selection was frozen.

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

- The model comparison tables in this README report validation results.
The separate locked test evaluation results are retained under
T14_D1_Submission/post_freeze_evaluation/final_locked_20261202/.
- Historical experiments were conducted under different conditions.
- The fusion sweep used earlier GCN-GRU and shared LSTM checkpoints.
- The fusion sweep was validation-only inference; it did not train a new fusion model.
- Validation performance does not guarantee equivalent performance on unseen test data.

## 9. Test-Set Status

Final model selection was frozen before the R027 test evaluation.

The locked evaluation was completed on 2 December 2026 using 571 test issue times and forecast horizons of 15, 30 and 60 minutes.

No neural retraining or test-based model selection was performed during this evaluation. The resulting predictions, metrics and metadata are retained under:

`T14_D1_Submission/post_freeze_evaluation/final_locked_20261202/`

No further test evaluation should be performed during report preparation.



## 10. Reproducibility and Safe Execution

### Environment

The D1 experiments were conducted using Python 3.12.7, PyTorch 2.11.0+cu128, NumPy 2.2.6, Pandas 2.3.3, h5py 3.16.0 and statsmodels 0.14.6. CUDA was available. The complete installed package snapshot is provided in `d1_environment_freeze.txt`.

The existing `requirements.txt`, `env.cpu.yml` and `env.gpu.yml` describe the legacy TensorFlow 1.x DCRNN environment and are retained for upstream compatibility.

### Upstream DCRNN reference assets

The `model/` directory, `data/model/` configurations and pretrained TensorFlow checkpoints, `requirements.txt`, `env.cpu.yml` and `env.gpu.yml` are retained from the upstream TensorFlow-based DCRNN implementation. They are reference assets and are not the implementation or environment used for the D1 PyTorch experiments.


### Data setup

Before running the smoke tests, provide the following local assets:

- `data/metr-la.h5` — METR-LA traffic-speed dataset
- `data/sensor_graph/adj_mx.pkl` — sensor adjacency graph
- `split_ids/train_ids.csv` — reviewed training issue IDs
- `split_ids/validation_ids.csv` — reviewed validation issue IDs
- `split_ids/test_ids.csv` — reviewed test issue IDs

The dataset and graph assets are not included in the repository. The smoke tests require all five assets above.
The dataset path is centralised through `d1_paths.py`.
The `METR_LA_PATH` environment variable can override the default
`data/metr-la.h5` location.

On Windows PowerShell, configure it with:

```powershell
$env:METR_LA_PATH = "$((Get-Location).Path)\data\metr-la.h5"

### Smoke test

Run the lightweight smoke test using:

```powershell
python checkpoint_smoke.py --data data/metr-la.h5
```

This checks data loading, baseline execution, simplified in-script neural model implementations, validation loss and unscored test-input inference. It uses small subsets and does not compute test metrics. It is a software smoke test, not a reproduction of the final trained model results.
The original lightweight smoke test completed successfully in 1.73 seconds.
It used 8 training samples, 8 validation samples and 8 unscored
test-input samples. It checks simplified in-script neural models
and baseline execution; it does not reproduce the final trained models.
### Saved checkpoints

Trained model checkpoints and associated experiment logs are stored under:

- `experiments_d1_controlled/`
- `experiments_d1_controlled/gat_gcngru/`
- `experiments_d1_cpu/`

### Locked test evaluation

The final locked test evaluation was completed on 2 December 2026. Its predictions, metrics and metadata are stored in:

`T14_D1_Submission/post_freeze_evaluation/final_locked_20261202/`

The evaluation used 571 test issue times and forecast horizons of 15, 30 and 60 minutes. Neural retraining and test-based model selection were not performed during this evaluation.

**Do not rerun `d1_final_locked_test_evaluation.py` for report preparation.** The locked test evaluation is already complete.

### Summary-only reproduction

To display the existing locked metrics and inspect saved prediction shapes without fitting models or recomputing test metrics, run:

```powershell
python summarise_locked_results.py
```

This script reads `test_metrics_all_systems.csv`, `evaluation_metadata.json` and the seven saved prediction files. It does not modify the locked evaluation outputs.


## 11. Historical training entry points

The following scripts are retained as training entry points:

| Script | Purpose |
|---|---|
| `d1_lstm_controlled.py` | Controlled shared LSTM training |
| `d1_integrated_gat_gcngru.py` | Integrated GAT-GCN-GRU training |
| `d1_remaining_experiments_cpu.py` | Remaining CPU experiment training |
| `gcngru_timed_run.py` | Timed GCN-GRU training |

Use `--help` to inspect supported arguments before running any training script. These are historical experiment entry points, not commands to rerun during report preparation. Exact original command lines are not established by the retained run log.

### R027 evaluation invocation

The one-time locked evaluation was invoked using:

```powershell
python d1_final_locked_test_evaluation.py
```

The evaluator refuses to run when its final output directory already exists. The completed R027 outputs are preserved in `T14_D1_Submission/post_freeze_evaluation/final_locked_20261202/`. Do not remove the directory or rerun the evaluation.




### Real-model smoke test

Run:

```powershell
python d1_real_model_smoke.py
```

This test imports the actual project model implementations and checks:

- Sensor-time CNN
- Graph Attention
- Attention Ablation
- GCN-GRU
- Shared Sensor LSTM
- Controlled Shared LSTM
- Integrated GAT-GCN-GRU
- Prediction fusion
- Historical Average baseline

It uses two training and two validation samples, performs one temporary optimizer update per neural model, and checks inference on two test-shaped input windows.

The test does not load test labels, calculate test metrics, save checkpoints, or modify existing experiment outputs. It completed successfully in 2.70 seconds.

This is a software smoke test, not a reproduction of trained-model performance.
