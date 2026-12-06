import csv
import hashlib
import json
import pickle
from pathlib import Path
from d1_paths import get_data_path
import h5py
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments_d1_corrected_fusion"
GCN_PATH = ROOT / "gcngru_best.pt"
LSTM_PATH = ROOT / "experiments_d1_controlled" / "lstm_seed22_best.pt"

HISTORY = 12
HORIZONS = (3, 6, 12)
WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)
BATCH_SIZE = 32


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


def load_ids(path):
    rows = np.genfromtxt(
        path, delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    return np.atleast_1d(rows)["issue_row"].astype(int)


def main():
    if not OUT.is_dir():
        raise FileNotFoundError(OUT)

    for path in (GCN_PATH, LSTM_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    torch.set_num_threads(10)
    torch.manual_seed(22)
    device = torch.device("cpu")

    gcn_ckpt = torch.load(GCN_PATH, map_location=device, weights_only=False)
    lstm_ckpt = torch.load(LSTM_PATH, map_location=device, weights_only=False)

    if lstm_ckpt.get("seed") != 22 or lstm_ckpt.get("epoch") != 23:
        raise ValueError("Selected LSTM is not the expected R023 seed-22 epoch-23 checkpoint.")

    if lstm_ckpt.get("train_issue_count") != 3995:
        raise ValueError("Unexpected LSTM training issue count.")
    if lstm_ckpt.get("validation_issue_count") != 285:
        raise ValueError("Unexpected LSTM validation issue count.")

    data_path = get_data_path(ROOT)
    with h5py.File(data_path, "r") as f:
        raw = f["df"]["block0_values"][:].astype(np.float32)

    n_rows, sensors = raw.shape
    train_end = int(0.7 * n_rows)
    validation_end = int(0.8 * n_rows)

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

    ckpt_mean = np.asarray(lstm_ckpt["mean"], dtype=np.float32).reshape(-1)
    ckpt_std = np.asarray(lstm_ckpt["std"], dtype=np.float32).reshape(-1)

    if not np.array_equal(mean, ckpt_mean):
        raise ValueError("Recomputed training mean differs from R023 checkpoint.")
    if not np.array_equal(std, ckpt_std):
        raise ValueError("Recomputed training std differs from R023 checkpoint.")

    scaled = np.where(observed, (raw - mean) / std, 0.0).astype(np.float32)

    train_ids = load_ids(ROOT / "split_ids" / "train_ids.csv")
    val_ids = load_ids(ROOT / "split_ids" / "validation_ids.csv")

    if len(train_ids) != 3995 or len(val_ids) != 285:
        raise ValueError("Unexpected train/validation split sizes.")

    target_rows = np.stack([[t + h for h in HORIZONS] for t in val_ids])

    if target_rows.min() < 0 or target_rows.max() >= validation_end:
        raise ValueError("Validation targets cross the validation partition boundary.")

    x = np.stack([
        np.stack([
            scaled[t - HISTORY + 1:t + 1],
            observed[t - HISTORY + 1:t + 1].astype(np.float32)
        ], axis=-1)
        for t in val_ids
    ]).astype(np.float32)

    y = scaled[target_rows].astype(np.float32)
    mask = observed[target_rows].astype(bool)

    with open(ROOT / "data" / "sensor_graph" / "adj_mx.pkl", "rb") as f:
        _, _, adjacency_raw = pickle.load(f, encoding="latin1")

    adjacency_raw = np.asarray(adjacency_raw, dtype=np.float32)
    adjacency = adjacency_raw / np.maximum(
        adjacency_raw.sum(axis=1, keepdims=True), 1e-8
    )

    gcn = GCNGRU(torch.from_numpy(adjacency)).to(device)
    gcn.load_state_dict(gcn_ckpt, strict=True)

    lstm = SharedSensorLSTM().to(device)
    lstm.load_state_dict(lstm_ckpt["model_state_dict"], strict=True)

    gcn.eval()
    lstm.eval()

    x_t = torch.from_numpy(x)
    gcn_predictions = []
    lstm_predictions = []

    with torch.no_grad():
        for start in range(0, len(x_t), BATCH_SIZE):
            batch = x_t[start:start + BATCH_SIZE]
            gcn_predictions.append(gcn(batch))
            lstm_predictions.append(lstm(batch))

    gcn_predictions = torch.cat(gcn_predictions).numpy()
    lstm_predictions = torch.cat(lstm_predictions).numpy()

    gcn_original = gcn_predictions * std[None, None, :] + mean[None, None, :]
    lstm_original = lstm_predictions * std[None, None, :] + mean[None, None, :]
    truth_original = y * std[None, None, :] + mean[None, None, :]

    results = []
    pooled_scores = {}

    for alpha in WEIGHTS:
        fused = alpha * gcn_original + (1.0 - alpha) * lstm_original
        errors = fused - truth_original
        valid_errors = errors[mask]

        pooled_scores[alpha] = float(np.mean(np.abs(valid_errors)))

        for j, horizon in enumerate(HORIZONS):
            valid = mask[:, j, :]
            e = errors[:, j, :][valid]
            actual = truth_original[:, j, :][valid]
            positive = actual > 0
            mape = (
                float(np.mean(np.abs(e[positive] / actual[positive])) * 100)
                if positive.any() else float("nan")
            )

            results.append({
                "alpha_gcn": alpha,
                "alpha_lstm": 1.0 - alpha,
                "horizon_minutes": horizon * 5,
                "MAE": float(np.mean(np.abs(e))),
                "RMSE": float(np.sqrt(np.mean(e ** 2))),
                "MAPE_percent": mape,
                "support": int(valid.sum())
            })

    best_alpha = min(pooled_scores, key=pooled_scores.get)

    fields = [
        "alpha_gcn", "alpha_lstm", "horizon_minutes",
        "MAE", "RMSE", "MAPE_percent", "support"
    ]

    with (OUT / "corrected_fusion_validation_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    np.savez_compressed(
        OUT / "corrected_fusion_validation_predictions.npz",
        issue_times=val_ids,
        gcn_predictions=gcn_original,
        lstm_predictions=lstm_original,
        truth=truth_original,
        mask=mask,
        mean=mean,
        std=std,
        horizons=np.array([15, 30, 60]),
        selected_alpha_gcn=np.float64(best_alpha)
    )

    metadata = {
        "status": "POST-FREEZE VALIDATION-ONLY FUSION",
        "selection_rule": "minimum pooled MAE across all valid targets and all three horizons",
        "selected_alpha_gcn": best_alpha,
        "selected_alpha_lstm": 1.0 - best_alpha,
        "pooled_validation_mae_by_alpha": {
            str(k): v for k, v in pooled_scores.items()
        },
        "validation_issue_count": len(val_ids),
        "train_issue_count": len(train_ids),
        "test_ids_loaded": False,
        "test_targets_loaded": False,
        "models_retrained": False,
        "gcn_checkpoint": str(GCN_PATH.relative_to(ROOT)),
        "gcn_checkpoint_sha256": sha256(GCN_PATH),
        "lstm_checkpoint": str(LSTM_PATH.relative_to(ROOT)),
        "lstm_checkpoint_sha256": sha256(LSTM_PATH),
        "lstm_seed": 22,
        "lstm_best_epoch": 23,
        "lstm_parameters": lstm_ckpt["parameters"],
        "gcn_parameters": sum(p.numel() for p in gcn.parameters() if p.requires_grad),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "threads": torch.get_num_threads()
    }

    with (OUT / "corrected_fusion_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nCORRECTED VALIDATION-ONLY FUSION")
    print("Selected GCN alpha:", best_alpha)
    print("Selected LSTM alpha:", 1.0 - best_alpha)
    print("Pooled validation MAE:", pooled_scores[best_alpha])
    print("\nPer-horizon metrics for selected global weight:")
    for row in results:
        if row["alpha_gcn"] == best_alpha:
            print(
                f"{row['horizon_minutes']} min | "
                f"MAE={row['MAE']:.4f} | "
                f"RMSE={row['RMSE']:.4f} | "
                f"MAPE={row['MAPE_percent']:.4f}% | "
                f"support={row['support']}"
            )

    print("\nSaved validation predictions, metrics and metadata to:", OUT)
    print("Test IDs loaded: NO")
    print("Test targets loaded: NO")
    print("Models retrained: NO")


if __name__ == "__main__":
    main()
