# Team 14 D1 — Model and Condition Selection Lock

## Lock date
22 November 2026

## Selection basis
The final model was selected using the controlled validation experiments only. The test partition was not used for model selection.

## Selected model
- Model: Shared Sensor LSTM
- Run ID: R023
- Random seed: 22
- Best epoch: 23
- Training samples: 3,995
- Input history: 12 time steps
- Forecast horizons: 3, 6 and 12 time steps (15, 30 and 60 minutes)
- Hidden dimension: 32
- Batch size: 16
- Optimizer: Adam
- Learning rate: 0.001
- Early stopping patience: 5 epochs
- Maximum training duration: 30 minutes
- Checkpoint: `experiments_d1_controlled/lstm_seed22_best.pt`
- Checkpoint SHA256: `2294DA423873C362D8DFE2DF60EFD5BF90A9159C60DA25A55F7D092EFA0D86F8`

## Controlled validation comparison

| Model | 15 min MAE | 30 min MAE | 60 min MAE |
|---|---:|---:|---:|
| Shared Sensor LSTM (R023) | 2.9007 | 3.4469 | 4.1910 |
| Integrated GAT-GCN-GRU (R024) | 3.2064 | 3.6701 | 4.3367 |

The Shared Sensor LSTM achieved lower validation MAE at all three forecast horizons in this controlled comparison.

## Selection rationale
The Shared Sensor LSTM is selected because it achieved the lowest validation MAE in the controlled comparison at 15, 30 and 60 minutes. The integrated GAT-GCN-GRU remains a documented comparison model.

Historical experiments and the separate fusion sweep used different checkpoints or experimental conditions. They are not treated as a fully controlled comparison for this selection.

## Test partition protection
No test-set evaluation was used to select this model or its conditions. The test partition remains reserved for evaluation after this lock is committed.

## Lock commit
To be filled with the Git commit hash that records this selection.
