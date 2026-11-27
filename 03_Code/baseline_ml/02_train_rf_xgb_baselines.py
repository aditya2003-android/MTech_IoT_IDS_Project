import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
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
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    weight_map = {c: (max_count / cnt) ** power for c, cnt in zip(classes, counts)}
    return np.array([weight_map[label] for label in y], dtype=np.float32)


def benchmark_latency(model, X_test: np.ndarray) -> dict:
    _ = model.predict_proba(X_test[:64])

    single_times_ms = []
    for i in range(300):
        row = X_test[i : i + 1]
        t0 = time.perf_counter()
        _ = model.predict_proba(row)
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_times_ms = []
    for i in range(0, 64 * 150, 64):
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


def compute_benign_fpr(y_true: np.ndarray, y_pred: np.ndarray, benign_id: int) -> float:
    """False Positive Rate: fraction of truly BENIGN flows flagged as any attack."""
    benign_mask = y_true == benign_id
    if benign_mask.sum() == 0:
        return 0.0
    false_alarms = (y_pred[benign_mask] != benign_id).sum()
    return float(false_alarms / benign_mask.sum())


def evaluate_model(
    model_name: str,
    task_name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    id_to_name: dict[int, str],
    benign_id: int,
    train_seconds: float,
) -> tuple[np.ndarray, dict]:
    num_classes = len(id_to_name)
    target_names = [id_to_name[i] for i in range(num_classes)]

    probs_test = model.predict_proba(X_test)
    preds_test = np.argmax(probs_test, axis=1)

    acc = float(accuracy_score(y_test, preds_test))
    macro_f1 = float(f1_score(y_test, preds_test, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, preds_test, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_test, preds_test, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, preds_test, average="macro", zero_division=0))
    fpr = compute_benign_fpr(y_test, preds_test, benign_id)

    report_dict = classification_report(
        y_test, preds_test, target_names=target_names, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv_path = METRICS_DIR / f"ls_{model_name}_{task_name}_report.csv"
    report_df.to_csv(report_csv_path)

    latency_stats = benchmark_latency(model, X_test)

    summary = {
        "model": model_name,
        "task": task_name,
        "num_classes": num_classes,
        "train_seconds": train_seconds,
        "test_accuracy": round(acc, 5),
        "test_macro_f1": round(macro_f1, 5),
        "test_weighted_f1": round(weighted_f1, 5),
        "test_macro_precision": round(macro_prec, 5),
        "test_macro_recall": round(macro_rec, 5),
        "benign_fpr": round(fpr, 5),
        "latency": latency_stats,
        "report_path": str(report_csv_path),
    }

    print(
        f"  [{model_name.upper():<3} | {task_name:<7}] "
        f"Acc: {acc:.4%} | Macro-F1: {macro_f1:.4%} | Weighted-F1: {weighted_f1:.4%} | "
        f"Benign FPR: {fpr:.4%} | Batch64: {latency_stats['batch64_per_flow_mean_ms']:.4f} ms/flow"
    )

    if task_name == "34class":
        min_rows = []
        for lbl in MINORITY_LABELS:
            if lbl in report_dict:
                m = report_dict[lbl]
                min_rows.append(
                    {
                        "Class": lbl,
                        "Support": int(m["support"]),
                        "Precision": round(m["precision"], 4),
                        "Recall": round(m["recall"], 4),
                        "F1-Score": round(m["f1-score"], 4),
                    }
                )
        summary["minority_classes"] = min_rows

    return probs_test, summary


def main() -> None:
    with open(METRICS_DIR / "dataset_split_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols = meta["feature_columns"]
    label_to_id = meta["label_to_id"]
    cat_to_id = meta["category_to_id"]
    id_to_label = {v: k for k, v in label_to_id.items()}
    id_to_cat = {v: k for k, v in cat_to_id.items()}

    print("Loading Leakage-Safe Parquet Splits...")
    train_df = pd.read_parquet(PROCESSED_DIR / "ls_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "ls_val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "ls_test.parquet")

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)

    all_summaries = {}
    pred_store = {
        "true_label": test_df["Label"].values,
        "true_category": test_df["Category"].values,
    }

    for task_name, col_name, id_map, benign_id in [
        ("8cat", "category_id", id_to_cat, cat_to_id["Benign"]),
        ("34class", "label_id", id_to_label, label_to_id["BENIGN"]),
    ]:
        print(f"\n{'=' * 75}")
        print(f"Leakage-Safe Baseline Comparison: Task = [{task_name}] ({len(id_map)} classes)")
        print(f"{'=' * 75}")

        y_train = train_df[col_name].to_numpy(dtype=np.int32)
        y_val = val_df[col_name].to_numpy(dtype=np.int32)
        y_test = test_df[col_name].to_numpy(dtype=np.int32)

        # 1. Random Forest Baseline (capped max_samples=400k per tree for fast, regularized CPU training)
        t0 = time.perf_counter()
        rf_model = RandomForestClassifier(
            n_estimators=150,
            max_depth=22,
            min_samples_leaf=2,
            max_samples=400_000,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        rf_model.fit(X_train, y_train)
        rf_train_s = round(time.perf_counter() - t0, 2)
        joblib.dump(rf_model, MODELS_DIR / f"ls_rf_{task_name}.joblib", compress=3)

        rf_probs, rf_sum = evaluate_model(
            "rf", task_name, rf_model, X_test, y_test, id_map, benign_id, rf_train_s
        )
        all_summaries[f"rf_{task_name}"] = rf_sum

        # 2. XGBoost Baseline
        sample_weights = compute_smoothed_sample_weights(y_train, power=0.5)
        t0 = time.perf_counter()
        xgb_model = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            objective="multi:softprob",
            num_class=len(id_map),
            eval_metric="mlogloss",
            early_stopping_rounds=25,
            random_state=RANDOM_SEED,
        )
        xgb_model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        xgb_train_s = round(time.perf_counter() - t0, 2)
        xgb_model.save_model(MODELS_DIR / f"ls_xgb_{task_name}.json")

        xgb_probs, xgb_sum = evaluate_model(
            "xgb", task_name, xgb_model, X_test, y_test, id_map, benign_id, xgb_train_s
        )
        all_summaries[f"xgb_{task_name}"] = xgb_sum

        # Store probabilities & entropy for downstream Retrieval + Uncertainty Evaluation
        eps = 1e-12
        for tag, probs in [("rf", rf_probs), ("xgb", xgb_probs)]:
            pred_ids = np.argmax(probs, axis=1)
            pred_store[f"{tag}_pred_{task_name}"] = [id_map[int(i)] for i in pred_ids]
            pred_store[f"{tag}_conf_{task_name}"] = np.max(probs, axis=1).astype(np.float32)
            pred_store[f"{tag}_entropy_{task_name}"] = (
                -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=1)
            ).astype(np.float32)

    print("\n=== MINORITY CLASS F1 COMPARISON (LEAKAGE-SAFE 34-CLASS) ===")
    rf_min = {r["Class"]: r for r in all_summaries["rf_34class"]["minority_classes"]}
    xgb_min = {r["Class"]: r for r in all_summaries["xgb_34class"]["minority_classes"]}
    comp_rows = []
    for lbl in MINORITY_LABELS:
        comp_rows.append(
            {
                "Class": lbl,
                "Support": xgb_min[lbl]["Support"],
                "RF_Recall": rf_min[lbl]["Recall"],
                "RF_F1": rf_min[lbl]["F1-Score"],
                "XGB_Recall": xgb_min[lbl]["Recall"],
                "XGB_F1": xgb_min[lbl]["F1-Score"],
            }
        )
    print(pd.DataFrame(comp_rows).to_string(index=False))

    out_json = METRICS_DIR / "rf_vs_xgb_leakage_safe.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)

    out_preds = PROCESSED_DIR / "ls_test_dual_ml_predictions.parquet"
    pd.DataFrame(pred_store).to_parquet(out_preds, index=False)

    print(f"\nSaved leakage-safe baseline comparison to: {out_json}")
    print(f"Saved dual-ML test predictions to       : {out_preds}")


if __name__ == "__main__":
    main()
