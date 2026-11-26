import json
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("02_Dataset/processed")
METRICS_DIR = Path("06_Results/metrics")
METRICS_DIR.mkdir(parents=True, exist_ok=True)

MINORITY_LABELS = {
    "DICTIONARYBRUTEFORCE",
    "BROWSERHIJACKING",
    "COMMANDINJECTION",
    "SQLINJECTION",
    "XSS",
    "BACKDOOR_MALWARE",
    "RECON-PINGSWEEP",
    "UPLOADING_ATTACK",
}


def evaluate_gate(df: pd.DataFrame, conf_col: str, ent_col: str, true_col: str, pred_col: str, thresholds: list[float]) -> pd.DataFrame:
    rows = []
    total = len(df)
    is_correct = (df[true_col] == df[pred_col]).to_numpy()
    is_minority = df["true_label"].isin(MINORITY_LABELS).to_numpy()
    total_minority = int(is_minority.sum())
    total_errors = int((~is_correct).sum())

    for tau in thresholds:
        escalate = (df[conf_col] < tau).to_numpy()
        fast_path = ~escalate

        n_escalated = int(escalate.sum())
        n_fast = int(fast_path.sum())
        esc_rate = n_escalated / total

        fast_acc = float(is_correct[fast_path].mean()) if n_fast > 0 else 1.0
        errors_caught = int((escalate & (~is_correct)).sum())
        error_capture_rate = errors_caught / total_errors if total_errors > 0 else 0.0

        minority_escalated = int((escalate & is_minority).sum())
        minority_esc_rate = minority_escalated / total_minority if total_minority > 0 else 0.0

        mean_ent_fast = float(df.loc[fast_path, ent_col].mean()) if n_fast > 0 else 0.0
        mean_ent_esc = float(df.loc[escalate, ent_col].mean()) if n_escalated > 0 else 0.0

        rows.append(
            {
                "conf_threshold": tau,
                "fast_path_flows": n_fast,
                "escalated_flows": n_escalated,
                "escalation_rate_pct": round(esc_rate * 100, 2),
                "fast_path_accuracy_pct": round(fast_acc * 100, 2),
                "error_capture_rate_pct": round(error_capture_rate * 100, 2),
                "minority_escalation_rate_pct": round(minority_esc_rate * 100, 2),
                "mean_entropy_fast_path": round(mean_ent_fast, 4),
                "mean_entropy_escalated": round(mean_ent_esc, 4),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    pred_path = PROCESSED_DIR / "test_fastpath_predictions.parquet"
    df = pd.read_parquet(pred_path)
    print(f"Loaded {len(df):,} test predictions from {pred_path}")

    thresholds = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

    curve_34 = evaluate_gate(df, "pred_conf_34", "pred_entropy_34", "true_label", "pred_label_34", thresholds)
    curve_8 = evaluate_gate(df, "pred_conf_8", "pred_entropy_8", "true_category", "pred_cat_8", thresholds)

    curve_34.to_csv(METRICS_DIR / "router_threshold_curve_34class.csv", index=False)
    curve_8.to_csv(METRICS_DIR / "router_threshold_curve_8cat.csv", index=False)

    # Per-class escalation breakdown at recommended operating point (tau = 0.80 on 34-class)
    tau_rec = 0.80
    df["escalated_34"] = df["pred_conf_34"] < tau_rec
    df["correct_34"] = df["true_label"] == df["pred_label_34"]

    per_class = (
        df.groupby("true_label")
        .agg(
            total_flows=("true_label", "count"),
            raw_accuracy_pct=("correct_34", lambda s: round(s.mean() * 100, 2)),
            escalation_rate_pct=("escalated_34", lambda s: round(s.mean() * 100, 2)),
            mean_confidence=("pred_conf_34", lambda s: round(s.mean(), 4)),
            mean_entropy=("pred_entropy_34", lambda s: round(s.mean(), 4)),
        )
        .sort_values("escalation_rate_pct", ascending=False)
        .reset_index()
    )
    per_class.to_csv(METRICS_DIR / "router_per_class_escalation_tau080.csv", index=False)

    print("\n=== 8-CATEGORY FAST-PATH CONFIDENCE ROUTING CURVE ===")
    print(curve_8.to_string(index=False))

    print("\n=== 34-CLASS FAST-PATH CONFIDENCE ROUTING CURVE ===")
    print(curve_34.to_string(index=False))

    print("\n=== TOP 12 MOST ESCALATED CLASSES AT TAU = 0.80 (34-CLASS) ===")
    print(per_class.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
