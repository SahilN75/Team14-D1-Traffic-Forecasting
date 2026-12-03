
from pathlib import Path
import json
import pandas as pd
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    results = root / "T14_D1_Submission/post_freeze_evaluation/final_locked_20261202"

    metrics_file = results / "test_metrics_all_systems.csv"
    metadata_file = results / "evaluation_metadata.json"

    metrics = pd.read_csv(metrics_file)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

    expected_systems = {
        "lstm_r023",
        "gcn_gru_no_attention",
        "cnn_r018",
        "gat_gcn_gru_r024",
        "corrected_fusion",
        "historical_average",
        "arima_201",
    }

    assert set(metrics["system"]) == expected_systems
    assert sorted(metrics["horizon_minutes"].unique()) == [15, 30, 60]
    assert len(metrics) == 21

    print("LOCKED TEST RESULTS — EXISTING METRICS")
    print(f"Evaluation timestamp: {metadata['timestamp']}")
    print(f"Test issue count: {metadata['test_issue_count']}")
    print(f"Evaluation time: {metadata['elapsed_seconds']} seconds")

    for metric in ["MAE", "RMSE", "MAPE_percent"]:
        print(f"\n{metric}")
        print(
            metrics.pivot(
                index="system",
                columns="horizon_minutes",
                values=metric
            ).round(4).to_string()
        )

    print("\nPrediction file shapes")
    for file in sorted(results.glob("*_predictions.npz")):
        with np.load(file, allow_pickle=False) as data:
            print(f"{file.name}: {data['predictions'].shape}")

    print("\nSUMMARY COMPLETE — NO MODEL FITTING OR TEST METRIC RECOMPUTATION")


if __name__ == "__main__":
    main()
