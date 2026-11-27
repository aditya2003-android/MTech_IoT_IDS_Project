import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("02_Dataset/processed")
METRICS_DIR = Path("06_Results/metrics")
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    with open(METRICS_DIR / "dataset_split_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    feature_cols = meta["feature_columns"]

    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Exact 64-bit hash of the 39 numeric feature values per row
    row_hashes = pd.util.hash_pandas_object(all_df[feature_cols], index=False).to_numpy()
    all_df["feat_hash"] = row_hashes

    total_rows = len(all_df)
    unique_hashes = int(all_df["feat_hash"].nunique())
    duplicate_rows = total_rows - unique_hashes

    # Check cross-split leakage (same feat_hash appearing in train AND test/val)
    train_hashes = set(all_df.loc[all_df["split"] == "train", "feat_hash"])
    val_hashes = all_df.loc[all_df["split"] == "val", "feat_hash"]
    test_hashes = all_df.loc[all_df["split"] == "test", "feat_hash"]

    val_leaked_rows = int(val_hashes.isin(train_hashes).sum())
    test_leaked_rows = int(test_hashes.isin(train_hashes).sum())

    # Check conflicting labels for identical 39-feature vectors
    label_per_hash = all_df.groupby("feat_hash")["Label"].nunique()
    conflicting_hashes = int((label_per_hash > 1).sum())
    conflicting_rows = int(all_df["feat_hash"].isin(label_per_hash[label_per_hash > 1].index).sum())

    report = {
        "total_sampled_rows": total_rows,
        "unique_feature_vectors": unique_hashes,
        "exact_duplicate_rows": duplicate_rows,
        "duplicate_rate_pct": round((duplicate_rows / total_rows) * 100, 2),
        "val_rows_matching_train_features": val_leaked_rows,
        "val_leakage_pct": round((val_leaked_rows / len(val_df)) * 100, 2),
        "test_rows_matching_train_features": test_leaked_rows,
        "test_leakage_pct": round((test_leaked_rows / len(test_df)) * 100, 2),
        "unique_hashes_with_conflicting_labels": conflicting_hashes,
        "total_rows_involved_in_label_conflicts": conflicting_rows,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = METRICS_DIR / "leakage_conflict_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== DATA QUALITY, DUPLICATE-FEATURE LEAKAGE & LABEL CONFLICT AUDIT ===")
    for k, v in report.items():
        print(f"  {k:<42}: {v:,}" if isinstance(v, int) else f"  {k:<42}: {v}")
    print(f"\nSaved audit report to: {out_path}")


if __name__ == "__main__":
    main()
