
import hashlib
import pickle
from pathlib import Path

import h5py
import numpy as np
import torch

from d1_paths import get_data_path
from d1_remaining_experiments_cpu import GCNGRU, SensorTimeCNN

ROOT = Path(__file__).resolve().parents[2]
DATA = get_data_path(ROOT)
GRAPH = ROOT / "data" / "sensor_graph" / "adj_mx.pkl"
SPLITS = ROOT / "split_ids"
CHECKPOINTS = ROOT / "T14_D1_Submission" / "post_freeze_evaluation" / "recovered_checkpoints"

HISTORY = 12
HORIZONS = (3, 6, 12)
BATCH = 2
DEVICE = torch.device("cpu")

EXPECTED_HASHES = {
    "no_attention_gcngru_best.pt": "8009D6215A83C3DF24298FFFBD273972C81576640A3E4275BCF0F98D6E9A1C82",
    "R018_cpu_cnn2d_best.pt": "1FA2E5043AB9AAFE1E9208EC10127A8A035907AE84CE565FF31F1BEE93AF9385",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def load_ids(filename):
    rows = np.genfromtxt(
        SPLITS / filename,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    return np.atleast_1d(rows)["issue_row"].astype(int)


def main():
    torch.set_num_threads(1)

    paths = [
        DATA,
        GRAPH,
        SPLITS / "validation_ids.csv",
        SPLITS / "test_ids.csv",
    ]

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)

    for filename, expected in EXPECTED_HASHES.items():
        path = CHECKPOINTS / filename
        if not path.exists():
            raise FileNotFoundError(path)

        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"Checkpoint hash mismatch: {filename}")

        print(f"{filename}: SHA256 verified")

    with h5py.File(DATA, "r") as file:
        raw = file["df"]["block0_values"][:].astype(np.float32)

    n_rows, sensors = raw.shape
    if sensors != 207:
        raise RuntimeError(f"Expected 207 sensors, found {sensors}")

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

    val_ids = load_ids("validation_ids.csv")[:BATCH]
    test_ids = load_ids("test_ids.csv")[:BATCH]

    def make_x(issue_ids):
        if np.any(issue_ids < HISTORY - 1) or np.any(issue_ids >= n_rows):
            raise ValueError("Invalid issue row")

        return torch.from_numpy(np.stack([
            inputs[t - HISTORY + 1:t + 1] for t in issue_ids
        ])).to(DEVICE)

    x_val = make_x(val_ids)
    x_test = make_x(test_ids)

    with open(GRAPH, "rb") as file:
        _, _, adjacency_raw = pickle.load(file, encoding="latin1")

    adjacency_raw = np.asarray(adjacency_raw, dtype=np.float32)
    adjacency = adjacency_raw / np.maximum(
        adjacency_raw.sum(axis=1, keepdims=True), 1e-8
    )
    adjacency_t = torch.from_numpy(adjacency).to(DEVICE)

    gcn_checkpoint = torch.load(
        CHECKPOINTS / "no_attention_gcngru_best.pt",
        map_location=DEVICE,
        weights_only=True,
    )

    cnn_checkpoint = torch.load(
        CHECKPOINTS / "R018_cpu_cnn2d_best.pt",
        map_location=DEVICE,
        weights_only=True,
    )

    models = {
        "No-attention GCN-GRU": (
            GCNGRU(adjacency_t),
            gcn_checkpoint,
        ),
        "CNN R018": (
            SensorTimeCNN(sensors),
            cnn_checkpoint["model_state_dict"],
        ),
    }

    print(f"\nMETR-LA: {n_rows} rows, {sensors} sensors")
    print(f"Validation input batch: {len(val_ids)}")
    print(f"Test input batch: {len(test_ids)}")
    print("\nCheckpoint inference checks")

    for name, (model, state) in models.items():
        model.load_state_dict(state, strict=True)
        model.to(DEVICE)
        model.eval()

        before = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

        with torch.inference_mode():
            val_prediction = model(x_val)
            test_prediction = model(x_test)

        expected_shape = (BATCH, len(HORIZONS), sensors)

        assert val_prediction.shape == expected_shape
        assert test_prediction.shape == expected_shape
        assert torch.isfinite(val_prediction).all()
        assert torch.isfinite(test_prediction).all()

        for key, value in model.state_dict().items():
            assert torch.equal(value, before[key]), f"Weights changed: {key}"

        print(
            f"{name}: checkpoint loaded, "
            f"validation inference OK, test-input inference OK, "
            f"weights unchanged"
        )

    print("\nTEST LABELS: NOT LOADED")
    print("TEST METRICS: NOT COMPUTED")
    print("TRAINING: NOT PERFORMED")
    print("CHECKPOINTS: NOT MODIFIED")
    print("SMOKE TEST: PASSED")


if __name__ == "__main__":
    main()
