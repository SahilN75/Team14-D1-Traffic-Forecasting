
import csv
import pickle
from pathlib import Path
from d1_paths import get_data_path
import h5py
import numpy as np
import torch
from torch import nn

HISTORY = 12
HORIZONS = (3, 6, 12)
DEVICE = torch.device("cpu")


class SharedSensorLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(2, 32, batch_first=True)
        self.head = nn.Linear(32, 3)

    def forward(self, x):
        b, t, n, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * n, t, f)
        _, (hidden, _) = self.lstm(x)
        prediction = self.head(hidden[-1])
        return prediction.reshape(b, n, 3).permute(0, 2, 1)


class IntegratedGATGCNGRU(nn.Module):
    def __init__(self, adjacency, adjacency_mask):
        super().__init__()
        self.register_buffer("A", adjacency)
        self.register_buffer("A_mask", adjacency_mask.bool())
        self.q = nn.Linear(2, 16)
        self.k = nn.Linear(2, 16)
        self.gc = nn.Linear(2, 32)
        self.gru = nn.GRU(32, 64, batch_first=True)
        self.head = nn.Linear(64, 3)

    def forward(self, x):
        b, steps, sensors, features = x.shape
        q = self.q(x)
        k = self.k(x)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (16 ** 0.5)
        scores = scores + torch.log(
            self.A.clamp_min(1e-12)
        ).view(1, 1, sensors, sensors)
        scores = scores.masked_fill(
            ~self.A_mask.view(1, 1, sensors, sensors), -1e4
        )
        attention = torch.softmax(scores, dim=-1)
        aggregated = torch.einsum(
            "btij,btjf->btif", attention, x
        )
        h = torch.relu(self.gc(aggregated))
        h = h.permute(0, 2, 1, 3).reshape(
            b * sensors, steps, 32
        )
        output, _ = self.gru(h)
        prediction = self.head(output[:, -1])
        return prediction.reshape(b, sensors, 3).permute(0, 2, 1)


def load_ids(path):
    rows = np.genfromtxt(
        path, delimiter=",", names=True,
        dtype=None, encoding="utf-8"
    )
    return np.atleast_1d(rows)["issue_row"].astype(int)


def evaluate(model, checkpoint, raw, observed, val_ids, output_path):
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_path}")

    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)

    scaled = np.where(
        observed, (raw - mean) / std, 0.0
    ).astype(np.float32)

    inputs = np.stack(
        [scaled, observed.astype(np.float32)], axis=-1
    )

    x_val = np.stack([
        inputs[t - HISTORY + 1:t + 1] for t in val_ids
    ]).astype(np.float32)

    target_rows = np.stack([
        [t + h for h in HORIZONS] for t in val_ids
    ])

    target_original = raw[target_rows]
    target_mask = observed[target_rows]

    model.eval()
    predictions = []

    with torch.no_grad():
        for start in range(0, len(x_val), 16):
            xb = torch.from_numpy(
                x_val[start:start + 16]
            ).to(DEVICE)
            predictions.append(model(xb).cpu().numpy())

    pred_scaled = np.concatenate(predictions, axis=0)
    pred_original = (
        pred_scaled * std[None, None, :] + mean[None, None, :]
    )

    rows = []

    for j, horizon in enumerate(HORIZONS):
        valid = target_mask[:, j, :]
        p = pred_original[:, j, :][valid]
        y = target_original[:, j, :][valid]

        error = p - y
        positive = y > 0

        mape = (
            float(np.mean(np.abs(error[positive] / y[positive])) * 100)
            if positive.any() else float("nan")
        )

        rows.append({
            "horizon_minutes": horizon * 5,
            "MAE": float(np.mean(np.abs(error))),
            "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAPE_percent": mape,
            "support": int(y.size)
        })

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "horizon_minutes", "MAE", "RMSE",
                "MAPE_percent", "support"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{output_path.name}")
    for row in rows:
        print(
            f"{row['horizon_minutes']} min | "
            f"MAE={row['MAE']:.4f} | "
            f"RMSE={row['RMSE']:.4f} | "
            f"MAPE={row['MAPE_percent']:.4f}% | "
            f"support={row['support']}"
        )


def main():
    root = Path(".").resolve()
    torch.set_num_threads(10)

    data_path = get_data_path(root)
    split_dir = root / "split_ids"
    graph_path = root / "data" / "sensor_graph" / "adj_mx.pkl"

    lstm_path = (
        root / "experiments_d1_controlled" / "lstm_seed22_best.pt"
    )
    gat_path = (
        root / "experiments_d1_controlled" / "gat_gcngru"
        / "gat_gcngru_seed22_best.pt"
    )

    lstm_output = (
        root / "experiments_d1_controlled"
        / "lstm_seed22_validation_metrics_original_units.csv"
    )
    gat_output = (
        root / "experiments_d1_controlled" / "gat_gcngru"
        / "gat_gcngru_seed22_validation_metrics_original_units.csv"
    )

    required = [
        data_path,
        split_dir / "train_ids.csv",
        split_dir / "validation_ids.csv",
        graph_path, lstm_path, gat_path
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    if lstm_output.exists() or gat_output.exists():
        raise FileExistsError(
            "An output metrics file already exists. "
            "No files were overwritten."
        )

    train_ids = load_ids(split_dir / "train_ids.csv")
    val_ids = load_ids(split_dir / "validation_ids.csv")

    if len(train_ids) != 3995 or len(val_ids) != 285:
        raise ValueError("Unexpected train/validation split sizes.")

    if np.intersect1d(train_ids, val_ids).size:
        raise ValueError("Training and validation IDs overlap.")

    max_row = int(val_ids.max() + max(HORIZONS) + 1)

    with h5py.File(data_path, "r") as f:
        dataset = f["df"]["block0_values"]
        n_rows, sensors = dataset.shape
        train_end = int(0.70 * n_rows)

        if max_row > n_rows:
            raise ValueError(
            "Validation targets extend beyond the dataset."
            )

        raw = dataset[:max_row].astype(np.float32)

    observed = raw != 0

    lstm_checkpoint = torch.load(
        lstm_path, map_location=DEVICE, weights_only=False
    )
    gat_checkpoint = torch.load(
        gat_path, map_location=DEVICE, weights_only=False
    )

    print("Validation-only evaluation")
    print("Test partition: NOT LOADED")
    print(f"Training issues: {len(train_ids)}")
    print(f"Validation issues: {len(val_ids)}")
    print(f"Dataset rows read: {max_row} of {n_rows}")

    lstm = SharedSensorLSTM().to(DEVICE)
    lstm.load_state_dict(lstm_checkpoint["model_state_dict"])

    if sum(p.numel() for p in lstm.parameters()) != 4707:
        raise ValueError("Unexpected LSTM parameter count.")

    with open(graph_path, "rb") as f:
        _, _, adjacency_raw = pickle.load(f, encoding="latin1")

    adjacency_raw = np.asarray(adjacency_raw, dtype=np.float32)

    if adjacency_raw.shape != (sensors, sensors):
        raise ValueError("Unexpected graph dimensions.")

    adjacency = adjacency_raw / np.maximum(
        adjacency_raw.sum(axis=1, keepdims=True), 1e-8
    )
    adjacency_mask = adjacency_raw > 0

    adjacency_t = torch.from_numpy(adjacency)
    mask_t = torch.from_numpy(adjacency_mask)

    gat = IntegratedGATGCNGRU(
        adjacency_t, mask_t
    ).to(DEVICE)

    gat.load_state_dict(gat_checkpoint["model_state_dict"])

    if sum(p.numel() for p in gat.parameters()) != 19203:
        raise ValueError("Unexpected GAT-GCN-GRU parameter count.")

    evaluate(
        lstm, lstm_checkpoint, raw, observed,
        val_ids, lstm_output
    )

    evaluate(
        gat, gat_checkpoint, raw, observed,
        val_ids, gat_output
    )

    print("\nBoth validation evaluations completed.")
    print("No model was retrained.")
    print("No test metrics were computed.")


if __name__ == "__main__":
    main()
