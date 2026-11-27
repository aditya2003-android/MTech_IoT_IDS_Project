import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROCESSED_DIR = Path("02_Dataset/processed")
METRICS_DIR = Path("06_Results/metrics")
METRICS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
HELD_OUT_CLASSES = ["SQLINJECTION", "XSS", "RECON-PINGSWEEP", "RECON-PORTSCAN"]


def main() -> None:
    t0 = time.perf_counter()
    with open(METRICS_DIR / "dataset_split_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    feature_cols = meta["feature_columns"]

    all_df = pd.concat(
        [
            pd.read_parquet(PROCESSED_DIR / "train.parquet"),
            pd.read_parquet(PROCESSED_DIR / "val.parquet"),
            pd.read_parquet(PROCESSED_DIR / "test.parquet"),
        ],
        ignore_index=True,
    )

    all_df["feat_hash"] = pd.util.hash_pandas_object(all_df[feature_cols], index=False).to_numpy()

    # 1. Closed-Set Leakage-Safe Splits (Grouped strictly by feat_hash -> 0% overlap)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_SEED)
    train_idx, temp_idx = next(gss1.split(all_df, all_df["label_id"], groups=all_df["feat_hash"]))
    train_df = all_df.iloc[train_idx].copy()
    temp_df = all_df.iloc[temp_idx].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=RANDOM_SEED)
    val_rel_idx, test_rel_idx = next(gss2.split(temp_df, temp_df["label_id"], groups=temp_df["feat_hash"]))
    val_df = temp_df.iloc[val_rel_idx].copy()
    test_df = temp_df.iloc[test_rel_idx].copy()

    # Verify 0.0% feature overlap across splits
    train_hashes = set(train_df["feat_hash"])
    val_hashes = set(val_df["feat_hash"])
    test_hashes = set(test_df["feat_hash"])
    assert len(train_hashes & val_hashes) == 0, "Leakage detected between train and val!"
    assert len(train_hashes & test_hashes) == 0, "Leakage detected between train and test!"
    assert len(val_hashes & test_hashes) == 0, "Leakage detected between val and test!"

    # Save closed-set leakage-safe splits (drop helper feat_hash before saving)
    train_df.drop(columns=["feat_hash"]).to_parquet(PROCESSED_DIR / "ls_train.parquet", index=False)
    val_df.drop(columns=["feat_hash"]).to_parquet(PROCESSED_DIR / "ls_val.parquet", index=False)
    test_df.drop(columns=["feat_hash"]).to_parquet(PROCESSED_DIR / "ls_test.parquet", index=False)

    # 2. Open-Set Splits for Experiments A & B (Exclude HELD_OUT_CLASSES from train & val)
    # Also exclude any feat_hash shared with held-out classes from train/val to prevent indirect leakage
    held_out_hashes = set(all_df.loc[all_df["Label"].isin(HELD_OUT_CLASSES), "feat_hash"])

    os_train_df = train_df[
        (~train_df["Label"].isin(HELD_OUT_CLASSES)) & (~train_df["feat_hash"].isin(held_out_hashes))
    ].copy()
    os_val_df = val_df[
        (~val_df["Label"].isin(HELD_OUT_CLASSES)) & (~val_df["feat_hash"].isin(held_out_hashes))
    ].copy()

    # For Experiment B: permitted labeled reference examples of held-out classes taken ONLY from train_df partition
    os_retrieval_ref_heldout = train_df[train_df["Label"].isin(HELD_OUT_CLASSES)].copy()

    # Test set remains full test_df (contains both known classes and HELD_OUT_CLASSES)
    os_train_df.drop(columns=["feat_hash"]).to_parquet(PROCESSED_DIR / "os_train.parquet", index=False)
    os_val_df.drop(columns=["feat_hash"]).to_parquet(PROCESSED_DIR / "os_val.parquet", index=False)
    os_retrieval_ref_heldout.drop(columns=["feat_hash"]).to_parquet(
        PROCESSED_DIR / "os_retrieval_heldout_ref.parquet", index=False
    )

    summary = {
        "random_seed": RANDOM_SEED,
        "closed_set_leakage_safe": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_val_overlap": 0,
            "train_test_overlap": 0,
            "val_test_overlap": 0,
        },
        "open_set_experiments_ab": {
            "held_out_classes": HELD_OUT_CLASSES,
            "os_train_rows": int(len(os_train_df)),
            "os_val_rows": int(len(os_val_df)),
            "os_test_total_rows": int(len(test_df)),
            "os_test_unseen_rows": int(test_df["Label"].isin(HELD_OUT_CLASSES).sum()),
            "exp_b_permitted_heldout_ref_rows": int(len(os_retrieval_ref_heldout)),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_meta = METRICS_DIR / "leakage_safe_split_metadata.json"
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== LEAKAGE-SAFE & OPEN-SET SPLITS CREATED ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved metadata to: {out_meta}")


if __name__ == "__main__":
    main()
