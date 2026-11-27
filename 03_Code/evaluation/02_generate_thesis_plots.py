import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS_DIR = Path("06_Results/metrics")
PLOTS_DIR = Path("06_Results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)


def plot_fig1_baselines(rf_xgb: dict) -> None:
    labels = ["8-Cat\nAccuracy", "8-Cat\nMacro-F1", "8-Cat\nBenign FPR", "34-Class\nAccuracy", "34-Class\nMacro-F1", "34-Class\nBenign FPR"]
    rf_vals = [
        rf_xgb["rf_8cat"]["test_accuracy"] * 100,
        rf_xgb["rf_8cat"]["test_macro_f1"] * 100,
        rf_xgb["rf_8cat"]["benign_fpr"] * 100,
        rf_xgb["rf_34class"]["test_accuracy"] * 100,
        rf_xgb["rf_34class"]["test_macro_f1"] * 100,
        rf_xgb["rf_34class"]["benign_fpr"] * 100,
    ]
    xgb_vals = [
        rf_xgb["xgb_8cat"]["test_accuracy"] * 100,
        rf_xgb["xgb_8cat"]["test_macro_f1"] * 100,
        rf_xgb["xgb_8cat"]["benign_fpr"] * 100,
        rf_xgb["xgb_34class"]["test_accuracy"] * 100,
        rf_xgb["xgb_34class"]["test_macro_f1"] * 100,
        rf_xgb["xgb_34class"]["benign_fpr"] * 100,
    ]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - width / 2, rf_vals, width, label="Random Forest (Grouped Split)", color="#4E79A7")
    b2 = ax.bar(x + width / 2, xgb_vals, width, label="XGBoost (Grouped Split)", color="#F28E2B")

    ax.set_ylabel("Percentage (%)")
    ax.set_title("Leakage-Safe Supervised Baselines: Random Forest vs. XGBoost (CICIoT2023)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig1_leakage_safe_rf_vs_xgb.png")
    plt.close()


def plot_fig2_selective_ablation(sel_res: dict) -> None:
    cls_only = sel_res["ablation_classifier_only"]
    ev_aware = sel_res["ablation_evidence_aware"]

    metrics = ["Accepted\nAccuracy (%)", "Automated\nCoverage (%)", "Accepted\nError (%)", "Accepted\nBenign FPR (%)"]
    cls_vals = [
        cls_only["accepted_accuracy_pct"],
        cls_only["test_coverage_pct"],
        cls_only["accepted_error_pct"],
        cls_only["accepted_benign_fpr_pct"],
    ]
    ev_vals = [
        ev_aware["accepted_accuracy_pct"],
        ev_aware["test_coverage_pct"],
        ev_aware["accepted_error_pct"],
        ev_aware["accepted_benign_fpr_pct"],
    ]

    x = np.arange(len(metrics))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    b1 = ax.bar(x - width / 2, cls_vals, width, label="Classifier-Only Gate (tau = 0.65)", color="#76B7B2")
    b2 = ax.bar(x + width / 2, ev_vals, width, label="Evidence-Aware Controller (tau = 0.65 + Evidence Checks)", color="#59A14F")

    ax.axhline(5.0, color="#E15759", linestyle="--", linewidth=1.2, label="Predeclared Max Accepted Error Target (5.0%)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Selective Prediction Ablation on Held-Out Test Set (Validation-Selected tau = 0.65)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper right")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig2_selective_prediction_ablation.png")
    plt.close()


def plot_fig3_experiment_a(ab_res: dict) -> None:
    exp_a = ab_res["experiment_a"]
    per_cls = pd.DataFrame(ab_res["experiment_b"]["per_held_out_class"])

    categories = ["All Held-Out\n(Cls-Only Gate)", "All Held-Out\n(Evidence-Aware)"] + per_cls["Class"].tolist()
    values = [
        exp_a["unknown_detection_recall_cls_only_pct"],
        exp_a["unknown_detection_recall_ev_aware_pct"],
    ] + per_cls["ExpA_Unknown_Flagged_Pct"].tolist()
    colors = ["#BAB0AC", "#E15759", "#4E79A7", "#4E79A7", "#4E79A7", "#4E79A7"]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    bars = ax.bar(categories, values, width=0.52, color=colors)

    ax.set_ylabel("Unknown Attack Abstention / Flagging Rate (%)")
    ax.set_title("Experiment A (Strict Open-Set): Unknown Attack Abstention Without Held-Out Indexing")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig3_experiment_a_open_set_abstention.png")
    plt.close()


def plot_fig4_experiment_b(ab_res: dict) -> None:
    per_cls = pd.DataFrame(ab_res["experiment_b"]["per_held_out_class"])
    classes = per_cls["Class"].tolist()
    top5_match = per_cls["ExpB_Retrieval_Match_Pct"].tolist()
    assisted_rec = per_cls["ExpB_Assisted_Recall_Pct"].tolist()

    x = np.arange(len(classes))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    b1 = ax.bar(x - width / 2, top5_match, width, label="Top-5 Neighbor Majority Match (%)", color="#B07AA1")
    b2 = ax.bar(x + width / 2, assisted_rec, width, label="Consensus-Gated Assisted Recall (%)", color="#FF9DA7")

    ax.set_ylabel("Percentage (%)")
    ax.set_title("Experiment B (Retrieval-Assisted): Neighbor Match vs. Consensus-Gated Recovery")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 38)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig4_experiment_b_retrieval_vs_consensus.png")
    plt.close()


def main() -> None:
    with open(METRICS_DIR / "rf_vs_xgb_leakage_safe.json", "r", encoding="utf-8") as f:
        rf_xgb = json.load(f)
    with open(METRICS_DIR / "evidence_selective_prediction_results.json", "r", encoding="utf-8") as f:
        sel_res = json.load(f)
    with open(METRICS_DIR / "experiments_ab_results.json", "r", encoding="utf-8") as f:
        ab_res = json.load(f)

    plot_fig1_baselines(rf_xgb)
    plot_fig2_selective_ablation(sel_res)
    plot_fig3_experiment_a(ab_res)
    plot_fig4_experiment_b(ab_res)

    saved = sorted(p.name for p in PLOTS_DIR.glob("*.png"))
    print("Generated 300-DPI thesis plots in 06_Results/plots/:")
    for name in saved:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
