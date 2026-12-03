import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pickle
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "metr-la.h5"
GRAPH = ROOT / "data" / "sensor_graph" / "adj_mx.pkl"
TRAIN = ROOT / "split_ids" / "train_ids.csv"
VAL = ROOT / "split_ids" / "validation_ids.csv"
CHECKPOINT = ROOT / "experiments_d1_controlled/gat_gcngru/gat_gcngru_seed22_best.pt"
REFERENCE = ROOT / "experiments_d1_controlled/gat_gcngru/gat_gcngru_seed22_validation_metrics_original_units.csv"
OUT = ROOT / "experiments_d1_r024_verification"

HISTORY = 12
HORIZONS = (3, 6, 12)
ATTENTION_HIDDEN = 16
GRAPH_HIDDEN = 32
HIDDEN_SIZE = 64

torch.set_num_threads(10)

class IntegratedGATGCNGRU(nn.Module):
    def __init__(self, adjacency, adjacency_mask):
        super().__init__()
        self.register_buffer("A", adjacency)
        self.register_buffer("A_mask", adjacency_mask.bool())
        self.q = nn.Linear(2, ATTENTION_HIDDEN)
        self.k = nn.Linear(2, ATTENTION_HIDDEN)
        self.gc = nn.Linear(2, GRAPH_HIDDEN)
        self.gru = nn.GRU(GRAPH_HIDDEN, HIDDEN_SIZE, batch_first=True)
        self.head = nn.Linear(HIDDEN_SIZE, len(HORIZONS))

    def forward(self, x):
        batch, steps, sensors, features = x.shape
        q = self.q(x)
        k = self.k(x)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (ATTENTION_HIDDEN ** 0.5)
        graph_prior = torch.log(self.A.clamp_min(1e-12))
        scores = scores + graph_prior.view(1, 1, sensors, sensors)
        scores = scores.masked_fill(~self.A_mask.view(1, 1, sensors, sensors), -1e4)
        attention = torch.softmax(scores, dim=-1)
        aggregated = torch.einsum("btij,btjf->btif", attention, x)
        h = torch.relu(self.gc(aggregated))
        h = h.permute(0, 2, 1, 3).reshape(batch * sensors, steps, GRAPH_HIDDEN)
        output, _ = self.gru(h)
        prediction = self.head(output[:, -1])
        return prediction.reshape(batch, sensors, len(HORIZONS)).permute(0, 2, 1)

def load_ids(path):
    rows = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return np.atleast_1d(rows)["issue_row"].astype(int)

train_ids = load_ids(TRAIN)
val_ids = load_ids(VAL)

assert len(train_ids) == 3995
assert len(val_ids) == 285
assert len(np.intersect1d(train_ids, val_ids)) == 0

with h5py.File(DATA, "r") as f:
    dataset = f["df"]["block0_values"]
    n_rows, sensors = dataset.shape

    train_end = int(0.70 * n_rows)
    validation_boundary = int(0.80 * n_rows)
    max_required = int(max(val_ids.max() + max(HORIZONS),
                           train_ids.max() + max(HORIZONS)))

    if max_required >= validation_boundary:
        raise RuntimeError("Validation window reaches the test partition.")

    raw = dataset[:max_required + 1].astype(np.float32)

observed = raw != 0
train_observed = observed[:train_end]
counts = np.maximum(train_observed.sum(axis=0), 1)

mean = ((raw[:train_end] * train_observed).sum(axis=0) / counts).astype(np.float32)
variance = (
    (((raw[:train_end] - mean) ** 2) * train_observed).sum(axis=0) / counts
)
std = np.sqrt(variance).astype(np.float32)
std[std < 1e-6] = 1.0

scaled = np.where(observed, (raw - mean) / std, 0.0).astype(np.float32)
inputs = np.stack([scaled, observed.astype(np.float32)], axis=-1)

x = np.stack([
    inputs[t - HISTORY + 1:t + 1] for t in val_ids
]).astype(np.float32)

target_rows = np.stack([[t + h for h in HORIZONS] for t in val_ids])
y = scaled[target_rows].astype(np.float32)
mask = observed[target_rows]

with open(GRAPH, "rb") as f:
    _, _, adjacency_raw = pickle.load(f, encoding="latin1")

adjacency_raw = np.asarray(adjacency_raw, dtype=np.float32)
adjacency = adjacency_raw / np.maximum(adjacency_raw.sum(axis=1, keepdims=True), 1e-8)
adjacency_mask = adjacency_raw > 0

checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)

assert checkpoint["model_name"] == "IntegratedGATGCNGRU"
assert checkpoint["seed"] == 22
assert checkpoint["best_epoch"] == 26
assert checkpoint["train_issue_count"] == 3995
assert checkpoint["validation_issue_count"] == 285
assert checkpoint["parameters"] == 19203
assert checkpoint["graph_edges"] == 1722

if not np.allclose(mean, checkpoint["mean"], rtol=1e-6, atol=1e-6):
    raise RuntimeError("Recomputed mean differs from checkpoint.")
if not np.allclose(std, checkpoint["std"], rtol=1e-6, atol=1e-6):
    raise RuntimeError("Recomputed std differs from checkpoint.")

model = IntegratedGATGCNGRU(
    torch.from_numpy(adjacency),
    torch.from_numpy(adjacency_mask)
)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

with torch.no_grad():
    prediction = model(torch.from_numpy(x)).numpy()

pred = prediction * std[None, None, :] + mean[None, None, :]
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

print("\nR024 CHECKPOINT VALIDATION REPRODUCTION")
print("Checkpoint SHA256:", hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest())
print("Seed:", checkpoint["seed"], "| Best epoch:", checkpoint["best_epoch"])
print("Parameters:", checkpoint["parameters"])
print("Graph edges:", checkpoint["graph_edges"])
print("Train issues:", len(train_ids), "| Validation issues:", len(val_ids))
print("Checkpoint normalization: MATCH")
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
    raise SystemExit("R024 validation metrics do not match the original CSV.")

OUT.mkdir(exist_ok=True)
with (OUT / "r024_checkpoint_validation_reproduced.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("Saved reproduced metrics to:", OUT)
