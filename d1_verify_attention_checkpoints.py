
import csv
import pickle
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")
HORIZONS = (3, 6, 12)
torch.set_num_threads(10)


class GraphAttention(nn.Module):
    def __init__(self, adjacency_mask):
        super().__init__()
        self.register_buffer("A_mask", adjacency_mask.bool())
        self.q = nn.Linear(2, 16)
        self.k = nn.Linear(2, 16)
        self.v = nn.Linear(2, 16)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        z = x[:, -1]
        q, k, v = self.q(z), self.k(z), self.v(z)
        scores = torch.matmul(q, k.transpose(1, 2)) / (q.shape[-1] ** 0.5)
        scores = scores.masked_fill(~self.A_mask.unsqueeze(0), -1e4)
        weights = scores.softmax(dim=-1)
        return self.head(torch.matmul(weights, v)).permute(0, 2, 1)


class AttentionAblation(nn.Module):
    def __init__(self, adjacency_mask):
        super().__init__()
        a = adjacency_mask.float()
        a = a / a.sum(dim=1, keepdim=True).clamp_min(1.0)
        self.register_buffer("A_mean", a)
        self.value = nn.Linear(2, 16)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        z = self.value(x[:, -1])
        aggregated = torch.matmul(self.A_mean.unsqueeze(0), z)
        return self.head(aggregated).permute(0, 2, 1)


def load_ids(path):
    rows = np.genfromtxt(
        path, delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    return np.atleast_1d(rows)["issue_row"].astype(int)


def calculate_metrics(pred, truth, mask, mean, std):
    pred = pred * std[None, None, :] + mean[None, None, :]
    truth = truth * std[None, None, :] + mean[None, None, :]

    results = []
    for j, horizon in enumerate(HORIZONS):
        valid = mask[:, j, :]
        p, y = pred[:, j, :][valid], truth[:, j, :][valid]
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
    data_path = ROOT / "data" / "metr-la.h5"
    graph_path = ROOT / "data" / "sensor_graph" / "adj_mx.pkl"
    train_path = ROOT / "split_ids" / "train_ids.csv"
    val_path = ROOT / "split_ids" / "validation_ids.csv"
    outdir = ROOT / "experiments_d1_cpu"

    with h5py.File(data_path, "r") as f:
        raw = f["df"]["block0_values"][:].astype(np.float32)

    n_rows, sensors = raw.shape
    observed = raw != 0
    train_end = int(0.7 * n_rows)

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
        observed, (raw - mean) / std, 0.0
    ).astype(np.float32)

    inputs = np.stack(
        [scaled, observed.astype(np.float32)], axis=-1
    )

    train_times = load_ids(train_path)
    val_times = load_ids(val_path)

    assert len(train_times) == 3995
    assert len(val_times) == 285

    x = np.stack([
        inputs[t - 11:t + 1] for t in val_times
    ]).astype(np.float32)

    target_rows = np.stack([
        [t + h for h in HORIZONS] for t in val_times
    ])

    assert np.all(target_rows < int(0.8 * n_rows)), \
        "Validation targets cross the validation boundary."

    y = scaled[target_rows].astype(np.float32)
    mask = observed[target_rows].astype(bool)

    x = torch.from_numpy(x).to(DEVICE)
    y = torch.from_numpy(y).to(DEVICE)
    mask = torch.from_numpy(mask).to(DEVICE)

    _, _, adjacency_raw = pickle.load(
        open(graph_path, "rb"), encoding="latin1"
    )
    adjacency_raw = np.asarray(adjacency_raw, dtype=np.float32)
    adjacency_mask = torch.from_numpy(adjacency_raw > 0)

    models = [
        (
            "graph_attention",
            GraphAttention(adjacency_mask),
            "graph_attention_best.pt",
            "graph_attention_validation_metrics.csv"
        ),
        (
            "attention_ablation",
            AttentionAblation(adjacency_mask),
            "attention_ablation_best.pt",
            "attention_ablation_validation_metrics.csv"
        )
    ]

    all_results = []
    print("VALIDATION-ONLY CHECKPOINT VERIFICATION")
    print("Train IDs:", len(train_times))
    print("Validation IDs:", len(val_times))
    print("Test IDs loaded: NO")
    print("Models retrained: NO")

    for name, model, checkpoint_name, csv_name in models:
        checkpoint_path = outdir / checkpoint_name
        saved_metrics_path = outdir / csv_name

        checkpoint = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=False
        )

        assert checkpoint["model_name"] == name
        assert checkpoint["seed"] == 22
        assert checkpoint["train_issue_count"] == 3995
        assert checkpoint["validation_issue_count"] == 285

        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        with torch.no_grad():
            prediction = model(x)

        results = calculate_metrics(
            prediction, y, mask,
            torch.from_numpy(mean),
            torch.from_numpy(std)
        )

        with open(saved_metrics_path, newline="") as f:
            saved = list(csv.DictReader(f))

        passed = True
        print(f"\n{name} | epoch={checkpoint['best_epoch']}")

        for actual, expected in zip(results, saved):
            matches = (
                abs(actual["MAE"] - float(expected["MAE"])) < 1e-4
                and abs(actual["RMSE"] - float(expected["RMSE"])) < 1e-4
                and abs(actual["MAPE_percent"] - float(expected["MAPE_percent"])) < 1e-4
                and actual["support"] == int(expected["support"])
            )

            passed &= matches
            print(
                f'{actual["horizon_minutes"]:2} min | '
                f'MAE={actual["MAE"]:.6f} | '
                f'RMSE={actual["RMSE"]:.6f} | '
                f'MAPE={actual["MAPE_percent"]:.6f}% | '
                f'support={actual["support"]} | '
                f'{"PASS" if matches else "FAIL"}'
            )

            all_results.append({
                "model": name,
                **actual
            })

        print("CHECKPOINT VERIFICATION:", "PASS" if passed else "FAIL")

        if not passed:
            raise RuntimeError(f"{name} validation metrics do not match.")

    output = ROOT / "experiments_d1_attention_verification"
    output.mkdir(exist_ok=True)

    with open(output / "attention_validation_reproduced.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "horizon_minutes", "MAE", "RMSE",
                           "MAPE_percent", "support"]
        )
        writer.writeheader()
        writer.writerows(all_results)

    print("\nALL ATTENTION CHECKPOINTS VERIFIED: PASS")
    print("Saved:", output / "attention_validation_reproduced.csv")
    print("Test data accessed: NO")


if __name__ == "__main__":
    main()
