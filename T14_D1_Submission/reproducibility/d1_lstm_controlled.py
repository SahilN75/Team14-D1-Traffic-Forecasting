
import argparse
import csv
import os
import random
import time
from pathlib import Path
from d1_paths import get_data_path
import h5py
import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


HISTORY = 12
HORIZONS = (3, 6, 12)
BATCH_SIZE = 16
HIDDEN_SIZE = 32
SEED = 22
MAX_EPOCHS = 30
MAX_MINUTES = 30
PATIENCE = 5


class SharedSensorLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(2, HIDDEN_SIZE, batch_first=True)
        self.head = nn.Linear(HIDDEN_SIZE, len(HORIZONS))

    def forward(self, x):
        batch, history, sensors, features = x.shape
        x = x.permute(0, 2, 1, 3).reshape(
            batch * sensors, history, features
        )
        _, (hidden, _) = self.lstm(x)
        prediction = self.head(hidden[-1])
        return prediction.reshape(
            batch, sensors, -1
        ).permute(0, 2, 1)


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
    split_dir = root / "split_ids"
    output_dir = root / "experiments_d1_controlled"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "lstm_seed22_best.pt"
    epoch_log_path = output_dir / "lstm_seed22_epochs.csv"
    run_log_path = output_dir / "lstm_seed22_run.csv"

    if not data_path.exists():
        raise FileNotFoundError(data_path)

    if (
        checkpoint_path.exists()
        or epoch_log_path.exists()
        or run_log_path.exists()
    ):
        raise FileExistsError(
            "Controlled LSTM outputs already exist. "
            "Use a new output directory; do not overwrite."
        )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(10)

    device = torch.device("cpu")
    process = psutil.Process(os.getpid())
    peak_memory = process.memory_info().rss / (1024 ** 2)

    print(f"Dataset: {data_path}")
    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print(f"CPU threads: {torch.get_num_threads()}")

    with h5py.File(data_path, "r") as f:
        raw = f["df"]["block0_values"][:].astype(np.float32)

    n, sensors = raw.shape
    train_end = int(0.70 * n)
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
        observed, (raw - mean) / std, 0.0
    ).astype(np.float32)

    inputs = np.stack(
        [scaled, observed.astype(np.float32)], axis=-1
    )

    def load_issue_times(filename):
        path = split_dir / filename
        rows = np.genfromtxt(
            path,
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf-8"
        )
        return np.atleast_1d(rows)["issue_row"].astype(int).tolist()

    train_times = load_issue_times("train_ids.csv")
    val_times = load_issue_times("validation_ids.csv")

    assert len(train_times) == 3995
    assert len(val_times) == 285

    def make_arrays(times):
        x_list, y_list, mask_list = [], [], []

        for t in times:
            x_list.append(inputs[t - HISTORY + 1:t + 1])
            targets = [t + h for h in HORIZONS]
            y_list.append(scaled[targets])
            mask_list.append(observed[targets])

        return (
            np.asarray(x_list, dtype=np.float32),
            np.asarray(y_list, dtype=np.float32),
            np.asarray(mask_list, dtype=bool),
        )

    x_train, y_train, m_train = make_arrays(train_times)
    x_val, y_val, m_val = make_arrays(val_times)

    train_dataset = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train),
        torch.from_numpy(m_train)
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    x_val_t = torch.from_numpy(x_val)
    y_val_t = torch.from_numpy(y_val)
    m_val_t = torch.from_numpy(m_val)

    model = SharedSensorLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    parameter_count = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    best_val = float("inf")
    best_epoch = 0
    stale_epochs = 0
    updates = 0
    epoch_rows = []
    stop_reason = "epochs"

    print(f"Training issues: {len(train_times)}")
    print(f"Validation issues: {len(val_times)}")
    print(f"Trainable parameters: {parameter_count}")
    print("Test partition will not be loaded or evaluated.")

    cpu_start = process.cpu_times()
    wall_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        if time.perf_counter() - wall_start >= MAX_MINUTES * 60:
            stop_reason = "clock"
            break

        model.train()
        loss_sum = 0.0
        batches = 0
        epoch_start = time.perf_counter()

        for xb, yb, mb in train_loader:
            if time.perf_counter() - wall_start >= MAX_MINUTES * 60:
                stop_reason = "clock"
                break

            xb = xb.to(device)
            yb = yb.to(device)
            mb = mb.to(device)

            optimizer.zero_grad()
            prediction = model(xb)
            loss = masked_mae(prediction, yb, mb)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            batches += 1
            updates += 1

        if batches == 0:
            stop_reason = "clock"
            break

        model.eval()
        with torch.no_grad():
            validation_prediction = model(x_val_t)
            validation_loss = masked_mae(
                validation_prediction, y_val_t, m_val_t
            ).item()

        epoch_seconds = time.perf_counter() - epoch_start
        train_average = loss_sum / batches

        peak_memory = max(
            peak_memory,
            process.memory_info().rss / (1024 ** 2)
        )

        print(
            f"Epoch {epoch}/{MAX_EPOCHS} | "
            f"train={train_average:.6f} | "
            f"validation={validation_loss:.6f} | "
            f"time={epoch_seconds:.1f}s | "
            f"batches={batches}"
        )

        epoch_rows.append({
            "epoch": epoch,
            "updates": updates,
            "train_masked_mae_scaled": train_average,
            "validation_masked_mae_scaled": validation_loss,
            "epoch_seconds": epoch_seconds
        })

        if validation_loss < best_val:
            best_val = validation_loss
            best_epoch = epoch
            stale_epochs = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "mean": mean,
                "std": std,
                "seed": SEED,
                "best_validation_mae_scaled": best_val,
                "epoch": best_epoch,
                "parameters": parameter_count,
                "train_issue_count": len(train_times),
                "validation_issue_count": len(val_times)
            }, checkpoint_path)
        else:
            stale_epochs += 1

        if stop_reason == "clock":
            break

        if stale_epochs >= PATIENCE:
            stop_reason = "early_stop"
            break

        if time.perf_counter() - wall_start >= MAX_MINUTES * 60:
            stop_reason = "clock"
            break

    elapsed = time.perf_counter() - wall_start
    cpu_end = process.cpu_times()
    cpu_seconds = (
        cpu_end.user + cpu_end.system
        - cpu_start.user - cpu_start.system
    )

    if not checkpoint_path.exists():
        raise RuntimeError("No best checkpoint was saved.")

    with epoch_log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "epoch", "updates", "train_masked_mae_scaled",
            "validation_masked_mae_scaled", "epoch_seconds"
        ])
        writer.writeheader()
        writer.writerows(epoch_rows)

    with run_log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "seed", "n_train", "n_validation", "epochs", "updates",
            "stop_reason", "elapsed_s", "cpu_s", "peak_mem_mb",
            "threads", "workers", "trainable_params",
            "best_validation_mae_scaled", "best_epoch"
        ])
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
            "best_epoch": best_epoch
        })

    print("\nControlled LSTM training complete.")
    print(f"Stop reason: {stop_reason}")
    print(f"Best validation MAE: {best_val:.6f}")
    print(f"Best epoch: {best_epoch}")
    print(f"Updates: {updates}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"CPU seconds: {cpu_seconds:.2f}")
    print(f"Peak memory MB: {peak_memory:.2f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Epoch log: {epoch_log_path}")
    print(f"Run log: {run_log_path}")


if __name__ == "__main__":
    main()
