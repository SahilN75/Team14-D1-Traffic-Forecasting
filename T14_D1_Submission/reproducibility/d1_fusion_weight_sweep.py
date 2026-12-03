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
WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)
BATCH_SIZE = 32


class GCNGRU(nn.Module):
    def __init__(self, adjacency):
        super().__init__()
        self.register_buffer("A", adjacency)
        self.gc = nn.Linear(2, 32)
        self.gru = nn.GRU(32, 64, batch_first=True)
        self.head = nn.Linear(64, 3)

    def forward(self, x):
        b, t, n, f = x.shape
        h = torch.relu(self.gc(torch.einsum("ij,btjf->btif", self.A, x)))
        h = h.permute(0, 2, 1, 3).reshape(b * n, t, -1)
        out, _ = self.gru(h)
        return self.head(out[:, -1]).reshape(b, n, 3).permute(0, 2, 1)


class SharedSensorLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(2, 32, batch_first=True)
        self.head = nn.Linear(32, 3)

    def forward(self, x):
        b, t, n, f = x.shape
        z = x.permute(0, 2, 1, 3).reshape(b * n, t, f)
        _, (hidden, _) = self.lstm(z)
        return self.head(hidden[-1]).reshape(b, n, 3).permute(0, 2, 1)


def calculate_metrics(pred, truth, mask, mean, std):
    pred = pred * std[None, None, :] + mean[None, None, :]
    truth = truth * std[None, None, :] + mean[None, None, :]
    results = []

    for j, horizon in enumerate(HORIZONS):
        valid = mask[:, j, :]
        p = pred[:, j, :][valid]
        y = truth[:, j, :][valid]
        error = p - y
        positive = y > 0
        mape = (torch.abs(error[positive] / y[positive]).mean() * 100).item()

        results.append({
            "horizon_minutes": horizon * 5,
            "MAE": torch.abs(error).mean().item(),
            "RMSE": torch.sqrt((error ** 2).mean()).item(),
            "MAPE_percent": mape,
            "support": int(y.numel())
        })

    return results


def main():
    root = Path(__file__).resolve().parent
    output = root / "experiments_d1_fusion_sweep"
    data_path = get_data_path(root)
    if output.exists():
        raise FileExistsError(
            f"{output} already exists. Nothing was overwritten."
        )

    torch.set_num_threads(10)
    torch.manual_seed(22)
    device = torch.device("cpu")

    required = [
        root / "data" / "metr-la.h5",
        root / "data" / "sensor_graph" / "adj_mx.pkl",
        root / "split_ids" / "validation_ids.csv",
        root / "gcngru_best.pt",
        root / "shared_lstm_best.pt",
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    lstm_checkpoint = torch.load(
        root / "shared_lstm_best.pt",
        map_location=device,
        weights_only=False
    )
    gcn_checkpoint = torch.load(
        root / "gcngru_best.pt",
        map_location=device,
        weights_only=False
    )

    with h5py.File(root / "data" / "metr-la.h5", "r") as f:
        raw = f["df"]["block0_values"][:].astype(np.float32)

    n_rows, sensors = raw.shape
    train_end = int(0.7 * n_rows)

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

    if not np.allclose(mean, lstm_checkpoint["mean"].reshape(-1), rtol=1e-5, atol=1e-5):
        raise ValueError("LSTM mean does not match recomputed training mean.")
    if not np.allclose(std, lstm_checkpoint["std"].reshape(-1), rtol=1e-5, atol=1e-5):
        raise ValueError("LSTM std does not match recomputed training std.")

    scaled = np.where(observed, (raw - mean) / std, 0.0).astype(np.float32)

    rows = np.genfromtxt(
        root / "split_ids" / "validation_ids.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8"
    )
    val_times = np.atleast_1d(rows)["issue_row"].astype(int)

    if len(val_times) != 285:
        raise ValueError(f"Expected 285 validation IDs, got {len(val_times)}.")

    target_rows = np.stack([[t + h for h in HORIZONS] for t in val_times])
    max_target = int(target_rows.max())

    if max_target >= int(0.8 * n_rows):
        raise ValueError("Validation target crosses into the test partition.")

    x = np.stack([
        np.stack([
            scaled[t - HISTORY + 1:t + 1],
            observed[t - HISTORY + 1:t + 1].astype(np.float32)
        ], axis=-1)
        for t in val_times
    ]).astype(np.float32)

    y = scaled[target_rows].astype(np.float32)
    mask = observed[target_rows].astype(bool)

    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(y).to(device)
    mask_t = torch.from_numpy(mask).to(device)
    mean_t = torch.from_numpy(mean).to(device)
    std_t = torch.from_numpy(std).to(device)

    with open(root / "data" / "sensor_graph" / "adj_mx.pkl", "rb") as f:
        _, _, adjacency_raw = pickle.load(f, encoding="latin1")

    adjacency_raw = np.asarray(adjacency_raw, dtype=np.float32)
    adjacency = adjacency_raw / np.maximum(
        adjacency_raw.sum(axis=1, keepdims=True), 1e-8
    )

    gcn = GCNGRU(torch.from_numpy(adjacency)).to(device)
    gcn.load_state_dict(gcn_checkpoint, strict=True)

    lstm = SharedSensorLSTM().to(device)
    lstm.load_state_dict(lstm_checkpoint["model_state_dict"], strict=True)

    gcn.eval()
    lstm.eval()

    gcn_predictions = []
    lstm_predictions = []

    with torch.no_grad():
        for start in range(0, len(x_t), BATCH_SIZE):
            batch = x_t[start:start + BATCH_SIZE]
            gcn_predictions.append(gcn(batch))
            lstm_predictions.append(lstm(batch))

    gcn_predictions = torch.cat(gcn_predictions, dim=0)
    lstm_predictions = torch.cat(lstm_predictions, dim=0)

    output.mkdir()

    fields = [
        "alpha_gcn",
        "alpha_lstm",
        "horizon_minutes",
        "MAE",
        "RMSE",
        "MAPE_percent",
        "support"
    ]
    result_rows = []

    for alpha in WEIGHTS:
        fused = alpha * gcn_predictions + (1.0 - alpha) * lstm_predictions
        metrics = calculate_metrics(fused, y_t, mask_t, mean_t, std_t)

        for metric in metrics:
            result_rows.append({
                "alpha_gcn": alpha,
                "alpha_lstm": 1.0 - alpha,
                **metric
            })

        print(f"\nAlpha GCN={alpha:.2f}, LSTM={1.0-alpha:.2f}")
        for metric in metrics:
            print(
                f"{metric['horizon_minutes']} min | "
                f"MAE={metric['MAE']:.6f} | "
                f"RMSE={metric['RMSE']:.6f} | "
                f"MAPE={metric['MAPE_percent']:.4f}% | "
                f"n={metric['support']}"
            )

    with (output / "fusion_weight_validation_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result_rows)

    print("\nValidation-only fusion sweep complete.")
    print("Test data: NOT LOADED.")
    print(f"Results: {output / 'fusion_weight_validation_metrics.csv'}")


if __name__ == "__main__":
    main()
