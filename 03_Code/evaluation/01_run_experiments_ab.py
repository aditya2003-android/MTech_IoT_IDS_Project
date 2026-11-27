import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path("02_Dataset/processed")
METRICS_DIR = Path("06_Results/metrics")
METRICS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TOP_K = 5
MAX_INDEX_PER_CLASS = 8_000


def compute_smoothed_sample_weights(y: np.ndarray, power: float = 0.5) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    weight_map = {c: (max_count / cnt) ** power for c, cnt in zip(classes, counts)}
    return np.array([weight_map[label] for label in y], dtype=np.float32)


def build_index(df: pd.DataFrame, feature_cols: list[str], scaler: StandardScaler):
    parts = []
    for _, grp in df.groupby("Label", sort=False):
        if len(grp) > MAX_INDEX_PER_CLASS:
            parts.append(grp.sample(n=MAX_INDEX_PER_CLASS, random_state=RANDOM_SEED))
        else:
            parts.append(grp)
    ref_df = pd.concat(parts, ignore_index=True)

    X_scaled = scaler.transform(ref_df[feature_cols].to_numpy(dtype=np.float32))
    norms = np.linalg.norm(X_scaled, axis=1, keepdims=True) + 1e-12
    X_norm = (X_scaled / norms).astype(np.float32)

    nn = NearestNeighbors(n_neighbors=TOP_K, metric="euclidean", algorithm="brute", n_jobs=-1)
    nn.fit(X_norm)
    return nn, ref_df["Label"].to_numpy(), len(ref_df)


def query_nn(X_raw: np.ndarray, scaler: StandardScaler, nn: NearestNeighbors, ref_labels: np.ndarray, batch_size: int = 25_000):
    X_scaled = scaler.transform(X_raw)
    norms = np.linalg.norm(X_scaled, axis=1, keepdims=True) + 1e-12
    X_norm = (X_scaled / norms).astype(np.float32)

    n = len(X_norm)
    top1_sim = np.empty(n, dtype=np.float32)
    nbr_maj = np.empty(n, dtype=object)
    nbr_agree = np.empty(n, dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        dists, idxs = nn.kneighbors(X_norm[start:end], return_distance=True)
        sims = 1.0 - 0.5 * (dists ** 2)
        top1_sim[start:end] = sims[:, 0]
        lbls = ref_labels[idxs]
        for i in range(end - start):
            vals, counts = np.unique(lbls[i], return_counts=True)
            best = int(np.argmax(counts))
            nbr_maj[start + i] = vals[best]
            nbr_agree[start + i] = counts[best] / TOP_K

    return top1_sim, nbr_maj, nbr_agree


def main() -> None:
    t0 = time.perf_counter()
    with open(METRICS_DIR / "dataset_split_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(METRICS_DIR / "leakage_safe_split_metadata.json", "r", encoding="utf-8") as f:
        ls_meta = json.load(f)

    feature_cols = meta["feature_columns"]
    held_out = set(ls_meta["open_set_experiments_ab"]["held_out_classes"])

    print("Loading Open-Set Training, Validation, Reference & Test Splits...")
    os_train = pd.read_parquet(PROCESSED_DIR / "os_train.parquet")
    os_val = pd.read_parquet(PROCESSED_DIR / "os_val.parquet")
    os_ref_heldout = pd.read_parquet(PROCESSED_DIR / "os_retrieval_heldout_ref.parquet")
    ls_test = pd.read_parquet(PROCESSED_DIR / "ls_test.parquet")

    # Map the 30 known classes to contiguous IDs 0..29
    known_classes = sorted(os_train["Label"].unique())
    known_to_id = {lbl: i for i, lbl in enumerate(known_classes)}
    id_to_known = {i: lbl for lbl, i in known_to_id.items()}

    X_train = os_train[feature_cols].to_numpy(dtype=np.float32)
    y_train = os_train["Label"].map(known_to_id).to_numpy(dtype=np.int32)
    X_val = os_val[feature_cols].to_numpy(dtype=np.float32)
    y_val = os_val["Label"].map(known_to_id).to_numpy(dtype=np.int32)
    X_test = ls_test[feature_cols].to_numpy(dtype=np.float32)
    y_test_true = ls_test["Label"].to_numpy()
    is_unseen = ls_test["Label"].isin(held_out).to_numpy()

    print(f"Training 30-Class Open-Set XGBoost Classifier (Held-out: {sorted(held_out)})...")
    w_train = compute_smoothed_sample_weights(y_train, power=0.5)
    clf = xgb.XGBClassifier(
        n_estimators=350,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device="cpu",
        n_jobs=-1,
        objective="multi:softprob",
        num_class=len(known_classes),
        eval_metric="mlogloss",
        early_stopping_rounds=25,
        random_state=RANDOM_SEED,
    )
    clf.fit(X_train, y_train, sample_weight=w_train, eval_set=[(X_val, y_val)], verbose=False)

    val_probs = clf.predict_proba(X_val)
    val_conf = np.max(val_probs, axis=1)
    val_preds = np.array([id_to_known[int(i)] for i in np.argmax(val_probs, axis=1)])
    val_true = os_val["Label"].to_numpy()

    test_probs = clf.predict_proba(X_test)
    test_conf = np.max(test_probs, axis=1)
    test_preds = np.array([id_to_known[int(i)] for i in np.argmax(test_probs, axis=1)])

    scaler = StandardScaler().fit(X_train)

    # =========================================================================
    # EXPERIMENT A: STRICT OPEN-SET EVALUATION (Index = os_train ONLY)
    # =========================================================================
    print("\nRunning Experiment A: Strict Open-Set Evaluation (Zero Held-Out in Index)...")
    nn_a, ref_lbl_a, ref_cnt_a = build_index(os_train, feature_cols, scaler)
    val_sim_a, val_maj_a, val_agr_a = query_nn(X_val, scaler, nn_a, ref_lbl_a)
    min_sim_a = float(np.percentile(val_sim_a, 10))

    # Validation-only threshold selection (error <= 5% on known validation set)
    val_ev_a = (val_sim_a >= min_sim_a) & (val_agr_a >= 0.60) & (val_maj_a == val_preds)
    val_corr = val_preds == val_true
    best_tau_a, best_cov_a = 0.80, -1.0
    for tau in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        acc_m = (val_conf >= tau) & val_ev_a
        if acc_m.sum() > 0:
            err = 1.0 - val_corr[acc_m].mean()
            cov = acc_m.mean()
            if err <= 0.05 and cov > best_cov_a:
                best_cov_a, best_tau_a = float(cov), tau

    test_sim_a, test_maj_a, test_agr_a = query_nn(X_test, scaler, nn_a, ref_lbl_a)
    test_ev_a = (test_sim_a >= min_sim_a) & (test_agr_a >= 0.60) & (test_maj_a == test_preds)

    # Abstention / Unknown flagging = NOT accepted by reliability controller
    flag_unknown_cls_only = test_conf < best_tau_a
    flag_unknown_ev_aware = ~((test_conf >= best_tau_a) & test_ev_a)

    unseen_recall_cls = float(flag_unknown_cls_only[is_unseen].mean())
    unseen_recall_ev = float(flag_unknown_ev_aware[is_unseen].mean())
    known_false_esc_ev = float(flag_unknown_ev_aware[~is_unseen].mean())
    unknown_prec_ev = float(is_unseen[flag_unknown_ev_aware].mean())
    unknown_f1_ev = float(f1_score(is_unseen, flag_unknown_ev_aware, zero_division=0))
    auroc_conf = float(roc_auc_score(is_unseen, 1.0 - test_conf))

    exp_a_summary = {
        "protocol": "Experiment A: Strict Open-Set",
        "held_out_classes": sorted(held_out),
        "indexed_records": ref_cnt_a,
        "val_selected_tau": best_tau_a,
        "unknown_detection_recall_cls_only_pct": round(unseen_recall_cls * 100, 2),
        "unknown_detection_recall_ev_aware_pct": round(unseen_recall_ev * 100, 2),
        "unknown_detection_precision_pct": round(unknown_prec_ev * 100, 2),
        "unknown_detection_f1": round(unknown_f1_ev, 4),
        "unknown_auroc_inv_conf": round(auroc_conf, 4),
        "known_class_false_escalation_pct": round(known_false_esc_ev * 100, 2),
        "unseen_falsely_accepted_as_known_pct": round((1.0 - unseen_recall_ev) * 100, 2),
    }

    # =========================================================================
    # EXPERIMENT B: RETRIEVAL-ASSISTED RECOGNITION (Index = os_train + ref_heldout)
    # =========================================================================
    print("Running Experiment B: Retrieval-Assisted Recognition (Permitted Held-Out Ref in Index)...")
    combined_ref_b = pd.concat([os_train, os_ref_heldout], ignore_index=True)
    nn_b, ref_lbl_b, ref_cnt_b = build_index(combined_ref_b, feature_cols, scaler)
    test_sim_b, test_maj_b, test_agr_b = query_nn(X_test, scaler, nn_b, ref_lbl_b)

    # Retrieval-assisted decision: when classifier abstains (conf < best_tau_a),
    # if retrieval neighbor consensus is strong (agr >= 0.60 & sim >= min_sim_a), adopt neighbor label
    abstain_mask = test_conf < best_tau_a
    strong_retrieval = (test_sim_b >= min_sim_a) & (test_agr_b >= 0.60)
    assisted_pred = np.where(abstain_mask & strong_retrieval, test_maj_b, test_preds)

    unseen_mask = is_unseen
    unseen_retrieval_recall_at_5 = float((test_maj_b[unseen_mask] == y_test_true[unseen_mask]).mean())
    unseen_assisted_recall = float((assisted_pred[unseen_mask] == y_test_true[unseen_mask]).mean())
    unseen_assisted_f1 = float(
        f1_score(y_test_true[unseen_mask], assisted_pred[unseen_mask], average="macro", zero_division=0)
    )
    ev_valid_b_unseen = float(strong_retrieval[unseen_mask].mean())

    per_unseen = []
    for cls in sorted(held_out):
        cm = y_test_true == cls
        per_unseen.append(
            {
                "Class": cls,
                "Test_Support": int(cm.sum()),
                "ExpA_Unknown_Flagged_Pct": round(float(flag_unknown_ev_aware[cm].mean()) * 100, 2),
                "ExpB_Retrieval_Match_Pct": round(float((test_maj_b[cm] == cls).mean()) * 100, 2),
                "ExpB_Assisted_Recall_Pct": round(float((assisted_pred[cm] == cls).mean()) * 100, 2),
            }
        )

    exp_b_summary = {
        "protocol": "Experiment B: Retrieval-Assisted Recognition",
        "held_out_classes": sorted(held_out),
        "indexed_records": ref_cnt_b,
        "unseen_retrieval_top5_match_pct": round(unseen_retrieval_recall_at_5 * 100, 2),
        "unseen_evidence_valid_rate_pct": round(ev_valid_b_unseen * 100, 2),
        "unseen_classifier_only_recall_pct": 0.0,
        "unseen_retrieval_assisted_recall_pct": round(unseen_assisted_recall * 100, 2),
        "unseen_retrieval_assisted_macro_f1": round(unseen_assisted_f1, 4),
        "per_held_out_class": per_unseen,
    }

    full_out = {
        "experiment_a": exp_a_summary,
        "experiment_b": exp_b_summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_json = METRICS_DIR / "experiments_ab_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_out, f, indent=2)

    print("\n=== EXPERIMENT A: STRICT OPEN-SET RESULTS (TABLE B2) ===")
    print(json.dumps(exp_a_summary, indent=2))

    print("\n=== EXPERIMENT B: RETRIEVAL-ASSISTED RESULTS (TABLE B2) ===")
    print(json.dumps({k: v for k, v in exp_b_summary.items() if k != "per_held_out_class"}, indent=2))
    print("\nPer-Held-Out-Class Breakdown:")
    print(pd.DataFrame(per_unseen).to_string(index=False))
    print(f"\nSaved Experiments A & B results to: {out_json}")


if __name__ == "__main__":
    main()
