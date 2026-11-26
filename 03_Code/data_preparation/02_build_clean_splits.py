import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = Path("02_Dataset/raw/MERGED_CSV")
PROCESSED_DIR = Path("02_Dataset/processed")
METRICS_DIR = Path("06_Results/metrics")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 250_000
MAX_PER_CLASS = 100_000
RANDOM_SEED = 42

CATEGORY_MAP = {
    "BENIGN": "Benign",
    "DDOS-ICMP_FLOOD": "DDoS",
    "DDOS-UDP_FLOOD": "DDoS",
    "DDOS-TCP_FLOOD": "DDoS",
    "DDOS-PSHACK_FLOOD": "DDoS",
    "DDOS-SYN_FLOOD": "DDoS",
    "DDOS-RSTFINFLOOD": "DDoS",
    "DDOS-SYNONYMOUSIP_FLOOD": "DDoS",
    "DDOS-ICMP_FRAGMENTATION": "DDoS",
    "DDOS-UDP_FRAGMENTATION": "DDoS",
    "DDOS-ACK_FRAGMENTATION": "DDoS",
    "DDOS-HTTP_FLOOD": "DDoS",
    "DDOS-SLOWLORIS": "DDoS",
    "DOS-UDP_FLOOD": "DoS",
    "DOS-TCP_FLOOD": "DoS",
    "DOS-SYN_FLOOD": "DoS",
    "DOS-HTTP_FLOOD": "DoS",
    "MIRAI-GREETH_FLOOD": "Mirai",
    "MIRAI-UDPPLAIN": "Mirai",
    "MIRAI-GREIP_FLOOD": "Mirai",
    "VULNERABILITYSCAN": "Recon",
    "RECON-HOSTDISCOVERY": "Recon",
    "RECON-OSSCAN": "Recon",
    "RECON-PORTSCAN": "Recon",
    "RECON-PINGSWEEP": "Recon",
    "MITM-ARPSPOOFING": "Spoofing",
    "DNS_SPOOFING": "Spoofing",
    "DICTIONARYBRUTEFORCE": "BruteForce",
    "BROWSERHIJACKING": "Web",
    "COMMANDINJECTION": "Web",
    "SQLINJECTION": "Web",
    "XSS": "Web",
    "BACKDOOR_MALWARE": "Web",
    "UPLOADING_ATTACK": "Web",
}


def main() -> None:
    start_time = time.perf_counter()
    rng = np.random.default_rng(RANDOM_SEED)

    counts_df = pd.read_csv(METRICS_DIR / "ciciot2023_class_counts.csv")
    class_totals = dict(zip(counts_df["Label"], counts_df["Count"]))
    keep_probs = {
        lbl: min(1.0, (MAX_PER_CLASS * 1.05) / cnt) for lbl, cnt in class_totals.items()
    }

    csv_files = sorted(RAW_DIR.glob("*.csv"))
    sampled_chunks = []
    dropped_bad_rows = 0

    for idx, csv_path in enumerate(csv_files, start=1):
        for chunk in pd.read_csv(csv_path, chunksize=CHUNK_SIZE, low_memory=False):
            labels = chunk["Label"].astype(str)
            probs = labels.map(keep_probs).to_numpy()
            mask = rng.random(len(chunk)) < probs
            sub = chunk.loc[mask].copy()
            if sub.empty:
                continue

            feature_cols = [c for c in sub.columns if c != "Label"]
            sub[feature_cols] = sub[feature_cols].replace([np.inf, -np.inf], np.nan)
            before = len(sub)
            sub = sub.dropna()
            dropped_bad_rows += before - len(sub)

            for col in feature_cols:
                sub[col] = sub[col].astype(np.float32)

            sampled_chunks.append(sub)

        if idx % 15 == 0 or idx == len(csv_files):
            elapsed = time.perf_counter() - start_time
            print(f"[{idx:02d}/{len(csv_files)}] Sampled & cleaned up to {csv_path.name} ({elapsed:.1f}s)")

    full_df = pd.concat(sampled_chunks, ignore_index=True)

    # Cap each class strictly at MAX_PER_CLASS while keeping the Label column intact
    capped_parts = []
    for _, group in full_df.groupby("Label", sort=False):
        if len(group) > MAX_PER_CLASS:
            capped_parts.append(group.sample(n=MAX_PER_CLASS, random_state=RANDOM_SEED))
        else:
            capped_parts.append(group)
    capped_df = pd.concat(capped_parts, ignore_index=True)

    capped_df["Category"] = capped_df["Label"].map(CATEGORY_MAP)
    if capped_df["Category"].isna().any():
        missing = capped_df.loc[capped_df["Category"].isna(), "Label"].unique().tolist()
        raise ValueError(f"Unmapped labels found: {missing}")

    label_classes = sorted(capped_df["Label"].unique())
    category_classes = sorted(capped_df["Category"].unique())
    label_to_id = {lbl: i for i, lbl in enumerate(label_classes)}
    cat_to_id = {cat: i for i, cat in enumerate(category_classes)}

    capped_df["label_id"] = capped_df["Label"].map(label_to_id).astype(np.int32)
    capped_df["category_id"] = capped_df["Category"].map(cat_to_id).astype(np.int32)

    train_df, temp_df = train_test_split(
        capped_df, test_size=0.30, stratify=capped_df["label_id"], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label_id"], random_state=RANDOM_SEED
    )

    train_path = PROCESSED_DIR / "train.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    test_path = PROCESSED_DIR / "test.parquet"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)

    meta = {
        "max_per_class": MAX_PER_CLASS,
        "random_seed": RANDOM_SEED,
        "dropped_nan_inf_rows_in_sample": int(dropped_bad_rows),
        "total_clean_rows": int(len(capped_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "feature_columns": [c for c in capped_df.columns if c not in {"Label", "Category", "label_id", "category_id"}],
        "label_to_id": label_to_id,
        "category_to_id": cat_to_id,
        "category_map": CATEGORY_MAP,
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }

    meta_path = METRICS_DIR / "dataset_split_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\n=== CLEAN STRATIFIED SPLITS CREATED ===")
    print(f"Total Clean Rows  : {len(capped_df):,}")
    print(f"Train / Val / Test: {len(train_df):,} / {len(val_df):,} / {len(test_df):,}")
    print(f"Saved Parquet     : {train_path}, {val_path}, {test_path}")
    print(f"Saved Metadata    : {meta_path}")


if __name__ == "__main__":
    main()
