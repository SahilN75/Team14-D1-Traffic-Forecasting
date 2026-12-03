
import argparse
import csv
import os
import pickle
import random
import time
from pathlib import Path
from d1_paths import get_data_path
import h5py
import numpy as np
import psutil
import torch
from torch import nn


HISTORY = 12
HORIZONS = (3, 6, 12)
SEED = 22
BATCH_SIZE = 32
HIDDEN_SIZE = 64
GRAPH_HIDDEN = 32
ATTENTION_HIDDEN = 16
MAX_EPOCHS = 30
MAX_MINUTES = 30
PATIENCE = 5


class IntegratedGATGCNGRU(nn.Module):
    def __init__(self, adjacency, adjacency_mask):
        super().__init__()

        self.register_buffer("A", adjacency)
        self.register_buffer("A_mask", adjacency_mask.bool())

        self.q = nn.Linear(2, ATTENTION_HIDDEN)
        self.k = nn.Linear(2, ATTENTION_HIDDEN)

        self.gc = nn.Linear(2, GRAPH_HIDDEN)
        self.gru = nn.GRU(
            GRAPH_HIDDEN, HIDDEN_SIZE, batch_first=True
        )
        self.head = nn.Linear(HIDDEN_SIZE, len(HORIZONS))

    def forward(self, x):
        batch, steps, sensors, features = x.shape

        q = self.q(x)
        k = self.k(x)

        scores = torch.matmul(
            q, k.transpose(-1, -2)
        ) / (ATTENTION_HIDDEN ** 0.5)

        graph_prior = torch.log(self.A.clamp_min(1e-12))
        scores = scores + graph_prior.view(1, 1, sensors, sensors)

        scores = scores.masked_fill(
            ~self.A_mask.view(1, 1, sensors, sensors),
            -1e4
        )

        attention = torch.softmax(scores, dim=-1)

        aggregated = torch.einsum(
            "btij,btjf->btif", attention, x
        )

        h = torch.relu(self.gc(aggregated))

        h = h.permute(0, 2, 1, 3).reshape(
            batch * sensors, steps, GRAPH_HIDDEN
        )

        output, _ = self.gru(h)

        prediction = self.head(output[:, -1])

        return prediction.reshape(
            batch, sensors, len(HORIZONS)
        ).permute(0, 2, 1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_issue_times(path):
    rows = np.genfromtxt(
        path,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8"
    )
    return np.atleast_1d(rows)["issue_row"].astype(int)


def masked_mae(prediction, target, mask):
    weights = mask.float()
    return (
        (torch.abs(prediction - target) * weights).sum()
        / weights.sum().clamp_min(1.0)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = Path(args.root).resolve()

    data_path = get_data_path(root)
    graph_path = root / "data" / "sensor_graph" / "adj_mx.pkl"
    train_path = root / "split_ids" / "train_ids.csv"
    val_path = root / "split_ids" / "validation_ids.csv"

    outdir = root / "experiments_d1_controlled" / "gat_gcngru"
    outdir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = outdir / "gat_gcngru_seed22_best.pt"
    epoch_log_path = outdir / "gat_gcngru_seed22_epochs.csv"
    run_log_path = outdir / "gat_gcngru_seed22_run.csv"

    for path in (data_path, graph_path, train_path, val_path):
        if not path.exists():
            raise FileNotFoundError(path)

    if any(
        path.exists()
        for path in (checkpoint_path, epoch_log_path, run_log_path)
    ):
        raise FileExistsError(
            "Integrated GAT-GCN-GRU outputs already exist. "
            "Use a new output directory; do not overwrite."
        )

    set_seed(SEED)
    torch.set_num_threads(10)

    device = torch.device("cpu")
    process = psutil.Process(os.getpid())

    print("Integrated GAT + GCN + GRU")
    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print(f"Threads: {torch.get_num_threads()}")
    print("Test partition will not be loaded or evaluated.")

    with h5py.File(data_path, "r") as f:
        raw = f["df"]["block0_values"][:].astype(np.float32)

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
        0.0
    ).astype(np.float32)

    inputs = np.stack(
        [scaled, observed.astype(np.float32)],
        axis=-1
    )

    train_times = load_issue_times(train_path)
    val_times = load_issue_times(val_path)

    if len(train_times) != 3995 or len(val_times) != 285:
        raise ValueError(
            f"Unexpected split sizes: "
            f"train={len(train_times)}, validation={len(val_times)}"
        )

    if len(np.intersect1d(train_times, val_times)) != 0:
        raise ValueError("Training and validation issue IDs overlap.")

    def make_arrays(times):
        x = np.stack([
            inputs[t - HISTORY + 1:t + 1]
            for t in times
        ]).astype(np.float32)

        target_rows = np.stack([
            [t + h for h in HORIZONS]
            for t in times
        ])

        y = scaled[target_rows].astype(np.float32)
        mask = observed[target_rows].astype(bool)

        return x, y, mask

    x_train, y_train, m_train = make_arrays(train_times)
    x_val, y_val, m_val = make_arrays(val_times)

    x_train_t = torch.from_numpy(x_train)
    y_train_t = torch.from_numpy(y_train)
    m_train_t = torch.from_numpy(m_train)

    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    m_val_t = torch.from_numpy(m_val).to(device)

    with open(graph_path, "rb") as f:
        ids, _, adjacency_raw = pickle.load(
            f, encoding="latin1"
        )

    adjacency_raw = np.asarray(
        adjacency_raw, dtype=np.float32
    )

    if adjacency_raw.shape != (sensors, sensors):
        raise ValueError(
            f"Graph shape {adjacency_raw.shape} "
            f"does not match sensor count {sensors}."
        )

    adjacency = adjacency_raw / np.maximum(
        adjacency_raw.sum(axis=1, keepdims=True),
        1e-8
    )

    adjacency_mask = adjacency_raw > 0

    if np.any(adjacency_mask.sum(axis=1) == 0):
        raise ValueError("Graph contains a zero-degree sensor.")

    adjacency_t = torch.from_numpy(adjacency).to(device)
    adjacency_mask_t = torch.from_numpy(adjacency_mask).to(device)

    model = IntegratedGATGCNGRU(
        adjacency_t, adjacency_mask_t
    ).to(device)

    parameter_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    if parameter_count > 250_000:
        raise RuntimeError(
            f"Model has {parameter_count} parameters; "
            "limit is 250,000."
        )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    print(f"METR-LA rows: {n_rows}")
    print(f"Sensors: {sensors}")
    print(f"Graph edges: {int(adjacency_mask.sum())}")
    print(f"Training issues: {len(train_times)}")
    print(f"Validation issues: {len(val_times)}")
    print(f"Trainable parameters: {parameter_count}")

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    updates = 0
    epoch_rows = []
    stop_reason = "epochs"

    peak_memory = process.memory_info().rss / (1024 ** 2)

    cpu_start = process.cpu_times()
    wall_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        if time.perf_counter() - wall_start >= MAX_MINUTES * 60:
            stop_reason = "clock"
            break

        model.train()

        permutation = torch.randperm(len(x_train_t))
        total_loss = 0.0
        batches = 0
        epoch_start = time.perf_counter()

        for begin in range(0, len(permutation), BATCH_SIZE):
            if time.perf_counter() - wall_start >= MAX_MINUTES * 60:
                stop_reason = "clock"
                break

            indices = permutation[begin:begin + BATCH_SIZE]

            xb = x_train_t[indices].to(device)
            yb = y_train_t[indices].to(device)
            mb = m_train_t[indices].to(device)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(xb)
            loss = masked_mae(prediction, yb, mb)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batches += 1
            updates += 1

        if batches == 0:
            stop_reason = "clock"
            break

        model.eval()

        with torch.no_grad():
            val_prediction = model(x_val_t)
            val_loss = masked_mae(
                val_prediction, y_val_t, m_val_t
            ).item()

        epoch_seconds = time.perf_counter() - epoch_start
        train_loss = total_loss / batches

        peak_memory = max(
            peak_memory,
            process.memory_info().rss / (1024 ** 2)
        )

        epoch_rows.append({
            "epoch": epoch,
            "train_masked_mae_scaled": train_loss,
            "validation_masked_mae_scaled": val_loss,
            "epoch_seconds": epoch_seconds,
            "updates_cumulative": updates
        })

        print(
            f"Epoch {epoch}/{MAX_EPOCHS} | "
            f"train={train_loss:.6f} | "
            f"validation={val_loss:.6f} | "
            f"seconds={epoch_seconds:.1f} | "
            f"updates={updates} | batches={batches}"
        )

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": "IntegratedGATGCNGRU",
                "seed": SEED,
                "best_epoch": best_epoch,
                "best_validation_mae_scaled": best_val,
                "train_issue_count": len(train_times),
                "validation_issue_count": len(val_times),
                "parameters": parameter_count,
                "mean": mean,
                "std": std,
                "graph_edges": int(adjacency_mask.sum()),
                "architecture": "dynamic graph attention -> GCN -> GRU"
            }, checkpoint_path)

        else:
            bad_epochs += 1

        if time.perf_counter() - wall_start >= MAX_MINUTES * 60:
            stop_reason = "clock"

        if stop_reason == "clock":
            break

        if bad_epochs >= PATIENCE:
            stop_reason = "early_stop"
            break

    elapsed = time.perf_counter() - wall_start

    cpu_end = process.cpu_times()
    cpu_seconds = (
        cpu_end.user + cpu_end.system
        - cpu_start.user - cpu_start.system
    )

    if not checkpoint_path.exists():
        raise RuntimeError(
            "No checkpoint was saved. No successful validation epoch."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        best_prediction = model(x_val_t)
        restored_val = masked_mae(
            best_prediction, y_val_t, m_val_t
        ).item()

    with epoch_log_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_masked_mae_scaled",
                "validation_masked_mae_scaled",
                "epoch_seconds",
                "updates_cumulative"
            ]
        )
        writer.writeheader()
        writer.writerows(epoch_rows)

    with run_log_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seed", "n_train", "n_validation",
                "epochs", "updates", "stop_reason",
                "elapsed_s", "cpu_s", "peak_mem_mb",
                "threads", "workers", "trainable_params",
                "best_validation_mae_scaled", "best_epoch",
                "graph_edges"
            ]
        )
        writer.writeheader()
        writer.writerow({
            "seed": SEED,
            "n_train": len(train_times),
            "n_validation": len(val_times),
            "epochs": len(epoch_rows),
            "updates": updates,
            "stop_reason": stop_reason,
            "elapsed_s": round(elapsed, 3),
            "cpu_s": round(cpu_seconds, 3),
            "peak_mem_mb": round(peak_memory, 2),
            "threads": torch.get_num_threads(),
            "workers": 0,
            "trainable_params": parameter_count,
            "best_validation_mae_scaled": best_val,
            "best_epoch": best_epoch,
            "graph_edges": int(adjacency_mask.sum())
        })

    print("\nIntegrated GAT-GCN-GRU training complete.")
    print(f"Stop reason: {stop_reason}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation MAE: {best_val:.6f}")
    print(f"Restored checkpoint validation MAE: {restored_val:.6f}")
    print(f"Updates: {updates}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"CPU seconds: {cpu_seconds:.2f}")
    print(f"Peak memory MB: {peak_memory:.2f}")
    print(f"Parameters: {parameter_count}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Epoch log: {epoch_log_path}")
    print(f"Run log: {run_log_path}")


if __name__ == "__main__":
    main()
