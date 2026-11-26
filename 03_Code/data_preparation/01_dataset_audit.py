import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("02_Dataset/raw/MERGED_CSV")
METRICS_DIR = Path("06_Results/metrics")
METRICS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 250_000


def main() -> None:
    start_time = time.perf_counter()
    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR.resolve()}")

    print(f"Found {len(csv_files)} CSV files in {RAW_DIR}")

    expected_cols = None
    schema_mismatches = []
    total_rows = 0
    total_nan_cells = 0
    total_inf_cells = 0
    label_counts = Counter()

    for idx, csv_path in enumerate(csv_files, start=1):
        file_rows = 0
        for chunk in pd.read_csv(csv_path, chunksize=CHUNK_SIZE, low_memory=False):
            cols = list(chunk.columns)
            if expected_cols is None:
                expected_cols = cols
            elif cols != expected_cols:
                schema_mismatches.append((csv_path.name, cols))

            file_rows += len(chunk)
            total_nan_cells += int(chunk.isna().sum().sum())

            num_df = chunk.select_dtypes(include=[np.number])
            total_inf_cells += int(np.isinf(num_df.to_numpy()).sum())

            label_counts.update(chunk["Label"].astype(str).value_counts().to_dict())

        total_rows += file_rows
        if idx % 10 == 0 or idx == len(csv_files):
            elapsed = time.perf_counter() - start_time
            print(f"[{idx:02d}/{len(csv_files)}] Processed {csv_path.name} | Cumulative rows: {total_rows:,} ({elapsed:.1f}s)")

    class_df = (
        pd.DataFrame(
            [{"Label": k, "Count": v, "Percentage": round((v / total_rows) * 100, 5)} for k, v in label_counts.items()]
        )
        .sort_values("Count", ascending=False)
        .reset_index(drop=True)
    )

    csv_out = METRICS_DIR / "ciciot2023_class_counts.csv"
    json_out = METRICS_DIR / "ciciot2023_audit.json"

    class_df.to_csv(csv_out, index=False)

    summary = {
        "total_files": len(csv_files),
        "total_rows": total_rows,
        "num_features": len(expected_cols) - 1 if expected_cols else 0,
        "feature_columns": expected_cols[:-1] if expected_cols else [],
        "target_column": expected_cols[-1] if expected_cols else None,
        "num_classes": len(class_df),
        "schema_mismatches": schema_mismatches,
        "total_nan_cells": total_nan_cells,
        "total_inf_cells": total_inf_cells,
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== CICIoT2023 FULL DATASET AUDIT ===")
    print(f"Total Rows       : {total_rows:,}")
    print(f"Features / Label : {summary['num_features']} features + '{summary['target_column']}'")
    print(f"Unique Classes   : {summary['num_classes']}")
    print(f"Schema Mismatches: {len(schema_mismatches)}")
    print(f"Total NaN Cells  : {total_nan_cells:,}")
    print(f"Total Inf Cells  : {total_inf_cells:,}")
    print(f"Saved metrics to : {csv_out} & {json_out}\n")
    print(class_df.to_string(index=False))


if __name__ == "__main__":
    main()
