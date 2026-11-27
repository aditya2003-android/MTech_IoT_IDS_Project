import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path("02_Dataset/processed")
MODELS_DIR = Path("05_Models")
METRICS_DIR = Path("06_Results/metrics")
METRICS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TOP_K = 5
MAX_INDEX_PER_CLASS = 10_000  # Up to 10k reference flows per class from ls_train (all minority flows kept)


def build_reference_index(train_df: pd.DataFrame, feature_cols: list[str]):
    """Build a training-only reference bank and cosine NearestNeighbors index."""
    ref_parts = []
    for _, grp in train_df.groupby("Label", sort=False):
        if len(grp) > MAX_INDEX_PER_CLASS:
            ref_parts.append(grp.sample(n=MAX_INDEX_PER_CLASS, random_state=RANDOM_SEED))
        else:
            ref_parts.append(grp)
    ref_df = pd.concat(ref_parts, ignore_index=True)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=np.float32))
    X_ref_scaled = scaler.transform(ref_df[feature_cols].to_numpy(dtype=np.float32))

    # L2-normalize so Euclidean distance maps monotonically to cosine similarity: cos_sim = 1 - (d^2)/2
    norms = np.linalg.norm(X_ref_scaled, axis=1, keepdims=True) + 1e-12
    X_ref_norm = (X_ref_scaled / norms).astype(np.float32)

    nn = NearestNeighbors(n_neighbors=TOP_K, metric="euclidean", algorithm="brute", n_jobs=-1)
    nn.fit(X_ref_norm)

    ref_labels = ref_df["Label"].to_numpy()
    ref_cats = ref_df["Category"].to_numpy()
    return scaler, nn, ref_labels, ref_cats, len(ref_df)


def query_and_validate_evidence(
    X_raw: np.ndarray,
    xgb_preds: np.ndarray,
    scaler: StandardScaler,
    nn: NearestNeighbors,
    ref_labels: np.ndarray,
    min_sim_threshold: float,
    batch_size: int = 25_000,
) -> pd.DataFrame:
    """Retrieve top-k neighbors and run relevance, provenance, and consistency checks."""
    X_scaled = scaler.transform(X_raw)
    norms = np.linalg.norm(X_scaled, axis=1, keepdims=True) + 1e-12
    X_norm = (X_scaled / norms).astype(np.float32)

    n = len(X_norm)
    top1_sim = np.empty(n, dtype=np.float32)
    mean_sim = np.empty(n, dtype=np.float32)
    neighbor_majority_label = np.empty(n, dtype=object)
    neighbor_agreement = np.empty(n, dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        dists, idxs = nn.kneighbors(X_norm[start:end], return_distance=True)
        sims = 1.0 - 0.5 * (dists ** 2)
        top1_sim[start:end] = sims[:, 0]
        mean_sim[start:end] = sims.mean(axis=1)

        nbr_lbls = ref_labels[idxs]
        for i in range(end - start):
            vals, counts = np.unique(nbr_lbls[i], return_counts=True)
            best_idx = int(np.argmax(counts))
            neighbor_majority_label[start + i] = vals[best_idx]
            neighbor_agreement[start + i] = counts[best_idx] / TOP_K

    # Evidence validation checks:
    # 1. Provenance check: all indexed records verified from ls_train (True by construction)
    provenance_ok = np.ones(n, dtype=bool)
    # 2. Relevance check: top-1 cosine similarity meets minimum threshold
    relevance_ok = top1_sim >= min_sim_threshold
    # 3. Consistency check: >= 3/5 neighbors agree AND match the classifier's predicted class
    consistency_ok = (neighbor_agreement >= 0.60) & (neighbor_majority_label == xgb_preds)

    evidence_valid = provenance_ok & relevance_ok & consistency_ok

    return pd.DataFrame(
        {
            "top1_cos_sim": top1_sim,
            "mean_cos_sim": mean_sim,
            "nbr_majority_label": neighbor_majority_label,
            "nbr_agreement": neighbor_agreement,
            "relevance_ok": relevance_ok,
            "consistency_ok": consistency_ok,
            "evidence_valid": evidence_valid,
        }
    )


def main() -> None:
    t0 = time.perf_counter()
    with open(METRICS_DIR / "dataset_split_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    feature_cols = meta["feature_columns"]
    id_to_label = {v: k for k, v in meta["label_to_id"].items()}

    print("Loading Leakage-Safe Splits & Trained 34-Class XGBoost Model...")
    train_df = pd.read_parquet(PROCESSED_DIR / "ls_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "ls_val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "ls_test.parquet")

    xgb_34 = xgb.XGBClassifier()
    xgb_34.load_model(MODELS_DIR / "ls_xgb_34class.json")

    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)

    val_probs = xgb_34.predict_proba(X_val)
    val_conf = np.max(val_probs, axis=1)
    val_preds = np.array([id_to_label[int(i)] for i in np.argmax(val_probs, axis=1)])
    val_true = val_df["Label"].to_numpy()

    test_probs = xgb_34.predict_proba(X_test)
    test_conf = np.max(test_probs, axis=1)
    test_preds = np.array([id_to_label[int(i)] for i in np.argmax(test_probs, axis=1)])
    test_true = test_df["Label"].to_numpy()

    print("Building Training-Only Reference Retrieval Index...")
    scaler, nn, ref_labels, _, ref_count = build_reference_index(train_df, feature_cols)
    print(f"Indexed {ref_count:,} verified training reference records (top-k={TOP_K}).")

    # Determine minimum similarity threshold from validation top-1 similarity (10th percentile)
    val_ev_raw = query_and_validate_evidence(X_val, val_preds, scaler, nn, ref_labels, min_sim_threshold=-1.0)
    min_sim_tau = float(np.percentile(val_ev_raw["top1_cos_sim"], 10))
    print(f"Validation-calibrated minimum cosine similarity threshold: {min_sim_tau:.4f}")

    val_ev = query_and_validate_evidence(X_val, val_preds, scaler, nn, ref_labels, min_sim_threshold=min_sim_tau)
    test_ev = query_and_validate_evidence(X_test, test_preds, scaler, nn, ref_labels, min_sim_threshold=min_sim_tau)

    # Validation-Only Selective Prediction Threshold Selection
    # Objective: Maximize coverage on ls_val subject to accepted prediction error <= 5.0%
    candidate_taus = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    val_correct = val_preds == val_true

    best_tau = 0.95
    best_cov = -1.0
    val_curve = []
    for tau in candidate_taus:
        accept_mask = (val_conf >= tau) & val_ev["evidence_valid"].to_numpy()
        cov = float(accept_mask.mean())
        acc_err = float(1.0 - val_correct[accept_mask].mean()) if accept_mask.sum() > 0 else 0.0
        val_curve.append({"tau": tau, "val_coverage": round(cov, 5), "val_accepted_error": round(acc_err, 5)})
        if acc_err <= 0.05 and cov > best_cov:
            best_cov = cov
            best_tau = tau

    # Single Frozen Evaluation on Held-Out Test Set (ls_test)
    test_correct = test_preds == test_true
    test_recall_at_5 = float((test_ev["nbr_majority_label"].to_numpy() == test_true).mean())
    test_ev_valid_rate = float(test_ev["evidence_valid"].mean())

    # Compare Classifier-Only Abstention vs. Evidence-Aware Abstention at best_tau
    cls_only_accept = test_conf >= best_tau
    ev_aware_accept = (test_conf >= best_tau) & test_ev["evidence_valid"].to_numpy()

    def summarize_policy(mask: np.ndarray, name: str) -> dict:
        cov = float(mask.mean())
        esc = 1.0 - cov
        acc = float(test_correct[mask].mean()) if mask.sum() > 0 else 1.0
        err = 1.0 - acc
        benign_mask = test_true == "BENIGN"
        accepted_benign_fpr = float(
            ((test_preds != "BENIGN") & benign_mask & mask).sum() / max(1, (benign_mask & mask).sum())
        )
        return {
            "policy": name,
            "selected_tau_on_val": best_tau,
            "test_coverage_pct": round(cov * 100, 2),
            "test_escalation_rate_pct": round(esc * 100, 2),
            "accepted_accuracy_pct": round(acc * 100, 2),
            "accepted_error_pct": round(err * 100, 2),
            "accepted_benign_fpr_pct": round(accepted_benign_fpr * 100, 2),
        }

    cls_only_stats = summarize_policy(cls_only_accept, "Classifier-Only Confidence Gate")
    ev_aware_stats = summarize_policy(ev_aware_accept, "Evidence-Aware Reliability Controller (Val-Selected)")

    # Save enriched test predictions + evidence validation for downstream Experiments A/B & LLM explanations
    test_out = test_ev.copy()
    test_out["true_label"] = test_true
    test_out["xgb_pred_34"] = test_preds
    test_out["xgb_conf_34"] = test_conf.astype(np.float32)
    test_out["accepted_final"] = ev_aware_accept
    test_out.to_parquet(PROCESSED_DIR / "ls_test_evidence_validated.parquet", index=False)

    results = {
        "reference_index_size": ref_count,
        "top_k": TOP_K,
        "min_cosine_sim_threshold": round(min_sim_tau, 5),
        "validation_threshold_search": val_curve,
        "test_retrieval_majority_match_rate_pct": round(test_recall_at_5 * 100, 2),
        "test_evidence_valid_rate_pct": round(test_ev_valid_rate * 100, 2),
        "ablation_classifier_only": cls_only_stats,
        "ablation_evidence_aware": ev_aware_stats,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_json = METRICS_DIR / "evidence_selective_prediction_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== RETRIEVAL, EVIDENCE VALIDATION & SELECTIVE PREDICTION (TABLE B3) ===")
    print(f"Validation-Selected Threshold (Error <= 5%): tau = {best_tau}")
    print(f"Test Retrieval Top-5 Majority Match Rate  : {results['test_retrieval_majority_match_rate_pct']}%")
    print(f"Test Evidence Valid Rate                  : {results['test_evidence_valid_rate_pct']}%")
    print("\nAblation Comparison on Held-Out Test Set:")
    print(pd.DataFrame([cls_only_stats, ev_aware_stats]).to_string(index=False))
    print(f"\nSaved results to: {out_json}")


if __name__ == "__main__":
    main()
