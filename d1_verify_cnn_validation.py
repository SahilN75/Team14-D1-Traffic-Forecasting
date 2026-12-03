import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "metr-la.h5"
TRAIN = ROOT / "split_ids" / "train_ids.csv"
VAL = ROOT / "split_ids" / "validation_ids.csv"
CHECKPOINT = ROOT / "experiments_d1_cpu" / "cnn2d_best.pt"
REFERENCE = ROOT / "experiments_d1_cpu" / "cnn2d_validation_metrics.csv"

torch.set_num_threads(10)
HISTORY = 12
HORIZONS = (3, 6, 12)

class SensorTimeCNN(nn.Module):
    def __init__(self, sensors):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, sensors)),
        )
        self.head = nn.Conv1d(16, 3, kernel_size=1)

    def forward(self, x):
        z = x.permute(0, 3, 1, 2)
        z = self.net(z).squeeze(2)
        return self.head(z)

def load_ids(path):
    rows = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return np.atleast_1d(rows)["issue_row"].astype(int)

with h5py.File(DATA, "r") as f:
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
    (((raw[:train_end] - mean) ** 2) * train_observed).sum(axis=0) / counts
)
std = np.sqrt(variance).astype(np.float32)
std[std < 1e-6] = 1.0

scaled = np.where(observed, (raw - mean) / std, 0.0).astype(np.float32)
inputs = np.stack([scaled, observed.astype(np.float32)], axis=-1)

train_ids = load_ids(TRAIN)
val_ids = load_ids(VAL)

assert len(train_ids) == 3995
assert len(val_ids) == 285

x = np.stack([
    inputs[t - HISTORY + 1:t + 1] for t in val_ids
]).astype(np.float32)

target_rows = np.stack([
    [t + h for h in HORIZONS] for t in val_ids
])

y = scaled[target_rows].astype(np.float32)
mask = observed[target_rows]

checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
assert checkpoint["model_name"] == "cnn2d"
assert checkpoint["seed"] == 22
assert checkpoint["best_epoch"] == 30
assert checkpoint["train_issue_count"] == 3995
assert checkpoint["validation_issue_count"] == 285

model = SensorTimeCNN(sensors)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

with torch.no_grad():
    prediction = model(torch.from_numpy(x))

pred = prediction.numpy() * std[None, None, :] + mean[None, None, :]
truth = y * std[None, None, :] + mean[None, None, :]

results = []
for j, horizon in enumerate(HORIZONS):
    valid = mask[:, j, :]
    p = pred[:, j, :][valid]
    actual = truth[:, j, :][valid]
    error = p - actual
    positive = actual > 0

    results.append({
        "horizon_minutes": horizon * 5,
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.square(error).mean())),
        "MAPE_percent": float(np.abs(error[positive] / actual[positive]).mean() * 100),
        "support": int(actual.size)
    })

with REFERENCE.open(newline="") as f:
    reference = list(csv.DictReader(f))

print("\nCNN CHECKPOINT VALIDATION REPRODUCTION")
print("Checkpoint SHA256:", hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest())
print("Seed:", checkpoint["seed"], "| Best epoch:", checkpoint["best_epoch"])
print("Train issues:", len(train_ids), "| Validation issues:", len(val_ids))
print("Test IDs loaded: NO | Test targets loaded: NO | Retraining: NO\n")

passed = True
for result, expected in zip(results, reference):
    print(
        f"{result['horizon_minutes']} min | "
        f"MAE={result['MAE']:.8f} | "
        f"RMSE={result['RMSE']:.8f} | "
        f"MAPE={result['MAPE_percent']:.8f}% | "
        f"support={result['support']}"
    )

    for key in ("MAE", "RMSE", "MAPE_percent"):
        if not np.isclose(result[key], float(expected[key]), rtol=1e-5, atol=1e-5):
            passed = False

    if result["support"] != int(expected["support"]):
        passed = False

print("\nVALIDATION MATCH:", "PASS" if passed else "FAIL")

if not passed:
    raise SystemExit("CNN validation metrics do not match the original CSV.")

out = ROOT / "experiments_d1_cnn_verification"
out.mkdir(exist_ok=True)

with (out / "cnn_checkpoint_validation_reproduced.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("Saved reproduced metrics to:", out)
