import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

PROCESSED_DIR = Path("02_Dataset/processed")
MODELS_DIR = Path("05_Models")
METRICS_DIR = Path("06_Results/metrics")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

MINORITY_LABELS = [
    "DICTIONARYBRUTEFORCE",
    "BROWSERHIJACKING",
    "COMMANDINJECTION",
    "SQLINJECTION",
    "XSS",
    "BACKDOOR_MALWARE",
    "RECON-PINGSWEEP",
    "UPLOADING_ATTACK",
]


def compute_smoothed_sample_weights(y: np.ndarray, power: float = 0.5) -> np.ndarray:
    """Inverse-frequency smoothed sample weights to boost rare attack recall."""
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    weight_map = {c: (max_count / cnt) ** power for c, cnt in zip(classes, counts)}
    return np.array([weight_map[label] for label in y], dtype=np.float32)


def benchmark_latency(model: xgb.XGBClassifier, X_test: np.ndarray) -> dict:
    """Measure single-flow and mini-batch (64 flows) CPU inference latency."""
    # Warm-up
    _ = model.predict_proba(X_test[:64])

    single_times_ms = []
    for i in range(500):
        row = X_test[i : i + 1]
        t0 = time.perf_counter()
        _ = model.predict_proba(row)
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_times_ms = []
    for i in range(0, 64 * 200, 64):
        batch = X_test[i : i + 64]
        t0 = time.perf_counter()
        _ = model.predict_proba(batch)
        batch_times_ms.append(((time.perf_counter() - t0) * 1000.0) / 64.0)

    return {
        "single_flow_mean_ms": round(float(np.mean(single_times_ms)), 4),
        "single_flow_p95_ms": round(float(np.percentile(single_times_ms, 95)), 4),
        "batch64_per_flow_mean_ms": round(float(np.mean(batch_times_ms)), 4),
        "batch64_throughput_flows_per_sec": round(1000.0 / float(np.mean(batch_times_ms)), 1),
    }


def train_and_evaluate(
    task_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    id_to_name: dict[int, str],
) -> tuple[xgb.XGBClassifier, np.ndarray, dict]:
    num_classes = len(id_to_name)
    target_names = [id_to_name[i] for i in range(num_classes)]

    print(f"\n{'=' * 60}")
    print(f"Training XGBoost Fast-Path [{task_name}] ({num_classes} classes)...")
    print(f"{'=' * 60}")

    sample_weights = compute_smoothed_sample_weights(y_train, power=0.5)

    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device="cpu",
        n_jobs=-1,
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        early_stopping_rounds=25,
        random_state=RANDOM_SEED,
    )

    t0 = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )
    train_seconds = round(time.perf_counter() - t0, 2)

    probs_test = model.predict_proba(X_test)
    preds_test = np.argmax(probs_test, axis=1)

    acc = float(accuracy_score(y_test, preds_test))
    macro_f1 = float(f1_score(y_test, preds_test, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, preds_test, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_test, preds_test, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, preds_test, average="macro", zero_division=0))

    report_dict = classification_report(
        y_test, preds_test, target_names=target_names, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv_path = METRICS_DIR / f"xgb_{task_name}_classification_report.csv"
    report_df.to_csv(report_csv_path)

    latency_stats = benchmark_latency(model, X_test)

    model_path = MODELS_DIR / f"xgb_fastpath_{task_name}.json"
    model.save_model(model_path)

    summary = {
        "task": task_name,
        "num_classes": num_classes,
        "best_iteration": int(model.best_iteration),
        "train_seconds": train_seconds,
        "test_accuracy": round(acc, 5),
        "test_macro_f1": round(macro_f1, 5),
        "test_weighted_f1": round(weighted_f1, 5),
        "test_macro_precision": round(macro_prec, 5),
        "test_macro_recall": round(macro_rec, 5),
        "latency": latency_stats,
        "model_path": str(model_path),
        "report_path": str(report_csv_path),
    }

    print(f"\n[{task_name}] Results on Test Set ({len(y_test):,} flows):")
    print(f"  Accuracy    : {acc:.4%}")
    print(f"  Macro-F1    : {macro_f1:.4%}")
    print(f"  Weighted-F1 : {weighted_f1:.4%}")
    print(
        f"  Latency     : {latency_stats['single_flow_mean_ms']:.4f} ms/flow (single) | "
        f"{latency_stats['batch64_per_flow_mean_ms']:.4f} ms/flow (batch-64, "
        f"{latency_stats['batch64_throughput_flows_per_sec']:,.0f} flows/s)"
    )

    if task_name == "34class":
        print("\nMinority Attack Class Performance (34-Class Model):")
        minority_rows = []
        for lbl in MINORITY_LABELS:
            if lbl in report_dict:
                m = report_dict[lbl]
                minority_rows.append(
                    {
                        "Class": lbl,
                        "Support": int(m["support"]),
                        "Precision": round(m["precision"], 4),
                        "Recall": round(m["recall"], 4),
                        "F1-Score": round(m["f1-score"], 4),
                    }
                )
        min_df = pd.DataFrame(minority_rows)
        print(min_df.to_string(index=False))
        summary["minority_classes"] = minority_rows

    return model, probs_test, summary


def main() -> None:
    with open(METRICS_DIR / "dataset_split_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols = meta["feature_columns"]
    id_to_label = {v: k for k, v in meta["label_to_id"].items()}
    id_to_cat = {v: k for k, v in meta["category_to_id"].items()}

    print("Loading Parquet splits...")
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)

    # 1. Train 8-Category Fast-Path Model
    _, probs_8, summary_8 = train_and_evaluate(
        task_name="8cat",
        X_train=X_train,
        y_train=train_df["category_id"].to_numpy(dtype=np.int32),
        X_val=X_val,
        y_val=val_df["category_id"].to_numpy(dtype=np.int32),
        X_test=X_test,
        y_test=test_df["category_id"].to_numpy(dtype=np.int32),
        id_to_name=id_to_cat,
    )

    # 2. Train 34-Class Fine-Grained Fast-Path Model
    _, probs_34, summary_34 = train_and_evaluate(
        task_name="34class",
        X_train=X_train,
        y_train=train_df["label_id"].to_numpy(dtype=np.int32),
        X_val=X_val,
        y_val=val_df["label_id"].to_numpy(dtype=np.int32),
        X_test=X_test,
        y_test=test_df["label_id"].to_numpy(dtype=np.int32),
        id_to_name=id_to_label,
    )

    # 3. Export Test Predictions + Shannon Entropy for Confidence-Gated Escalation Router
    eps = 1e-12
    entropy_34 = -np.sum(probs_34 * np.log(np.clip(probs_34, eps, 1.0)), axis=1)
    max_prob_34 = np.max(probs_34, axis=1)
    pred_id_34 = np.argmax(probs_34, axis=1)

    entropy_8 = -np.sum(probs_8 * np.log(np.clip(probs_8, eps, 1.0)), axis=1)
    max_prob_8 = np.max(probs_8, axis=1)
    pred_id_8 = np.argmax(probs_8, axis=1)

    routing_df = pd.DataFrame(
        {
            "true_label": test_df["Label"].values,
            "true_category": test_df["Category"].values,
            "pred_label_34": [id_to_label[int(i)] for i in pred_id_34],
            "pred_conf_34": max_prob_34.astype(np.float32),
            "pred_entropy_34": entropy_34.astype(np.float32),
            "pred_cat_8": [id_to_cat[int(i)] for i in pred_id_8],
            "pred_conf_8": max_prob_8.astype(np.float32),
            "pred_entropy_8": entropy_8.astype(np.float32),
        }
    )
    routing_out = PROCESSED_DIR / "test_fastpath_predictions.parquet"
    routing_df.to_parquet(routing_out, index=False)

    benchmark_out = METRICS_DIR / "xgb_fastpath_summary.json"
    with open(benchmark_out, "w", encoding="utf-8") as f:
        json.dump({"8cat": summary_8, "34class": summary_34}, f, indent=2)

    print(f"\nSaved fast-path summary to : {benchmark_out}")
    print(f"Saved routing predictions to: {routing_out}")


if __name__ == "__main__":
    main()
