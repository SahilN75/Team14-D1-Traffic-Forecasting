
import pickle
import time
from pathlib import Path
from d1_paths import get_data_path
import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

from d1_remaining_experiments_cpu import (
    SensorTimeCNN,
    GraphAttention,
    AttentionAblation,
    GCNGRU,
    SharedSensorLSTM as CPUSharedSensorLSTM,
)
from d1_integrated_gat_gcngru import IntegratedGATGCNGRU
from d1_lstm_controlled import SharedSensorLSTM as ControlledLSTM


ROOT = Path(__file__).resolve().parent
data_path = get_data_path(ROOT)
GRAPH = ROOT / "data" / "sensor_graph" / "adj_mx.pkl"
SPLITS = ROOT / "split_ids"

HISTORY = 12
HORIZONS = (3, 6, 12)
BATCH = 2
DEVICE = torch.device("cpu")


def load_ids(filename):
    rows = np.genfromtxt(
        SPLITS / filename,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    return np.atleast_1d(rows)["issue_row"].astype(int)


def masked_mae(prediction, target, mask):
    weights = mask.float()
    return (
        (torch.abs(prediction - target) * weights).sum()
        / weights.sum().clamp_min(1.0)
    )


def historical_average_smoke(df, issue_rows, train_end):
    values = df.to_numpy(dtype=np.float32)
    observed = values != 0
    train_values = values[:train_end]
    train_observed = observed[:train_end]

    counts = train_observed.sum(axis=0)
    sums = np.where(train_observed, train_values, 0).sum(axis=0)
    means = np.divide(
        sums,
        counts,
        out=np.zeros(values.shape[1], dtype=np.float32),
        where=counts > 0,
    )

    train_index = df.index[:train_end]
    slots = (
        train_index.dayofweek * 288
        + train_index.hour * 12
        + train_index.minute // 5
    )

    history = {}
    for key in np.unique(slots):
        selected = slots == key
        vals = train_values[selected]
        obs = train_observed[selected]
        cnt = obs.sum(axis=0)
        sm = np.where(obs, vals, 0).sum(axis=0)
        history[int(key)] = np.divide(
            sm,
            cnt,
            out=means.copy(),
            where=cnt > 0,
        )

    predictions = []
    for issue in issue_rows:
        sample = []
        for horizon in HORIZONS:
            target_row = issue + horizon
            timestamp = df.index[target_row]
            key = (
                timestamp.dayofweek * 288
                + timestamp.hour * 12
                + timestamp.minute // 5
            )
            sample.append(history.get(int(key), means))
        predictions.append(sample)

    return np.asarray(predictions, dtype=np.float32)


def main():
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(22)
    np.random.seed(22)

    for path in (data_path, GRAPH, SPLITS / "train_ids.csv",
                 SPLITS / "validation_ids.csv", SPLITS / "test_ids.csv"):
        if not path.exists():
            raise FileNotFoundError(path)

    with h5py.File(data_path, "r") as file:
        raw = file["df"]["block0_values"][:].astype(np.float32)

    n_rows, sensors = raw.shape
    train_end = int(0.70 * n_rows)

    observed = raw != 0
    train_observed = observed[:train_end]
    counts = np.maximum(train_observed.sum(axis=0), 1)

    mean = (
        (raw[:train_end] * train_observed).sum(axis=0) / counts
    ).astype(np.float32)

    variance = (
        (((raw[:train_end] - mean) ** 2) * train_observed).sum(axis=0)
        / counts
    )
    std = np.sqrt(variance).astype(np.float32)
    std[std < 1e-6] = 1.0

    scaled = np.where(
        observed,
        (raw - mean) / std,
        0.0,
    ).astype(np.float32)

    inputs = np.stack(
        [scaled, observed.astype(np.float32)],
        axis=-1,
    )

    train_ids = load_ids("train_ids.csv")[:BATCH]
    val_ids = load_ids("validation_ids.csv")[:BATCH]
    test_ids = load_ids("test_ids.csv")[:BATCH]

    def make_x(issue_ids):
        return torch.from_numpy(np.stack([
            inputs[t - HISTORY + 1:t + 1] for t in issue_ids
        ]))

    def make_y(issue_ids):
        target_rows = np.stack([
            [t + horizon for horizon in HORIZONS]
            for t in issue_ids
        ])
        y = scaled[target_rows]
        mask = observed[target_rows]
        return (
            torch.from_numpy(y.astype(np.float32)),
            torch.from_numpy(mask.astype(np.float32)),
        )

    x_train = make_x(train_ids).to(DEVICE)
    y_train, mask_train = make_y(train_ids)
    y_train = y_train.to(DEVICE)
    mask_train = mask_train.to(DEVICE)

    x_val = make_x(val_ids).to(DEVICE)
    y_val, mask_val = make_y(val_ids)
    y_val = y_val.to(DEVICE)
    mask_val = mask_val.to(DEVICE)

    # Test issue IDs are used only to construct input windows.
    x_test = make_x(test_ids).to(DEVICE)

    with open(GRAPH, "rb") as file:
        _, _, adjacency_raw = pickle.load(file, encoding="latin1")

    adjacency_raw = np.asarray(adjacency_raw, dtype=np.float32)
    adjacency = adjacency_raw / np.maximum(
        adjacency_raw.sum(axis=1, keepdims=True), 1e-8
    )

    adjacency_t = torch.from_numpy(adjacency).to(DEVICE)
    adjacency_mask = torch.from_numpy(adjacency_raw > 0).to(DEVICE)

    models = {
        "CNN": SensorTimeCNN(sensors),
        "Graph Attention": GraphAttention(adjacency_mask),
        "Attention Ablation": AttentionAblation(adjacency_mask),
        "GCN-GRU": GCNGRU(adjacency_t),
        "Shared LSTM": CPUSharedSensorLSTM(),
        "Controlled LSTM": ControlledLSTM(),
        "Integrated GAT-GCN-GRU": IntegratedGATGCNGRU(
            adjacency_t, adjacency_mask
        ),
    }

    validation_predictions = {}
    test_predictions = {}

    print(f"METR-LA: {n_rows} rows, {sensors} sensors")
    print(
        f"Smoke batches: train={len(train_ids)}, "
        f"validation={len(val_ids)}, test inputs={len(test_ids)}"
    )
    print("\nActual model checks")

    for name, model in models.items():
        model = model.to(DEVICE)
        model.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        optimizer.zero_grad()

        prediction = model(x_train)
        assert prediction.shape == (BATCH, 3, sensors)
        loss = masked_mae(prediction, y_train, mask_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_prediction = model(x_val)
            test_prediction = model(x_test)

        assert val_prediction.shape == (BATCH, 3, sensors)
        assert test_prediction.shape == (BATCH, 3, sensors)
        assert torch.isfinite(val_prediction).all()
        assert torch.isfinite(test_prediction).all()

        validation_predictions[name] = val_prediction
        test_predictions[name] = test_prediction

        val_loss = masked_mae(
            val_prediction, y_val, mask_val
        ).item()

        print(
            f"{name}: train loss={loss.item():.5f}, "
            f"validation loss={val_loss:.5f}, "
            f"test input inference=OK"
        )

    # Exercise the saved-study fusion structure without scoring test data.
    with torch.no_grad():
        fusion_val = (
            0.0 * validation_predictions["GCN-GRU"]
            + 1.0 * validation_predictions["Controlled LSTM"]
        )
        fusion_test = (
            0.0 * test_predictions["GCN-GRU"]
            + 1.0 * test_predictions["Controlled LSTM"]
        )

    assert fusion_val.shape == (BATCH, 3, sensors)
    assert fusion_test.shape == (BATCH, 3, sensors)

    print("\nPrediction fusion: validation and test-input inference OK")

    # Historical Average: training history only, no test targets or metrics.
    df = pd.read_hdf(data_path)
    ha_val = historical_average_smoke(df, val_ids, train_end)
    ha_test = historical_average_smoke(df, test_ids, train_end)

    assert ha_val.shape == (BATCH, 3, sensors)
    assert ha_test.shape == (BATCH, 3, sensors)

    print("Historical Average: validation and test-input predictions OK")

    print("\nTEST METRICS: NOT COMPUTED")
    print("TEST LABELS: NOT LOADED")
    print("CHECKPOINTS: NOT SAVED")
    print("EXPERIMENT OUTPUTS: NOT MODIFIED")
    print(f"Total smoke time: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
