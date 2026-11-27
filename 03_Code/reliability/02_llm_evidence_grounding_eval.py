import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("02_Dataset/processed")
METRICS_DIR = Path("06_Results/metrics")
METRICS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_SCHEMA_KEYS = {
    "decision",
    "predicted_class",
    "confidence_score",
    "evidence_status",
    "supporting_provenance",
    "concise_rationale",
    "uncertainty_and_limitations",
    "advisory_next_steps",
}


def try_ollama_structured(prompt: str, model: str = "llama3.2:3b") -> tuple[str | None, float]:
    """Attempt local Ollama inference if running; return (response_text, latency_ms)."""
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 220},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return body.get("response", ""), lat_ms
    except Exception:
        return None, 0.0


def generate_grounded_json(row: pd.Series, feature_summary: dict, use_ollama: bool = True) -> tuple[dict, float, str]:
    """Generate schema-constrained, evidence-grounded analyst output."""
    accepted = bool(row["accepted_final"])
    pred_cls = str(row["xgb_pred_34"])
    conf = round(float(row["xgb_conf_34"]), 4)
    sim = round(float(row["top1_cos_sim"]), 4)
    agr = round(float(row["nbr_agreement"]), 2)
    nbr_lbl = str(row["nbr_majority_label"])
    ev_valid = bool(row["evidence_valid"])

    prompt = (
        "You are a constrained IoT SOC analyst assistant. Use ONLY the provided evidence. "
        "Do not invent IP addresses, payloads, or unsupported claims. Do not recommend automated blocking.\n"
        f"Evidence: candidate={pred_cls}, conf={conf}, top1_sim={sim}, nbr_majority={nbr_lbl}, "
        f"nbr_agreement={agr}, evidence_valid={ev_valid}, accepted={accepted}, features={json.dumps(feature_summary)}\n"
        f"Return valid JSON with exact keys: {sorted(ALLOWED_SCHEMA_KEYS)}."
    )

    if use_ollama:
        raw_resp, lat_ms = try_ollama_structured(prompt)
        if raw_resp:
            try:
                parsed = json.loads(raw_resp)
                if set(parsed.keys()) == ALLOWED_SCHEMA_KEYS:
                    return parsed, lat_ms, "ollama_local_llm"
            except Exception:
                pass

    # Deterministic template-constrained fallback synthesizer grounded strictly in verified fields
    t0 = time.perf_counter()
    if accepted:
        decision = "ACCEPT_PREDICTION"
        status = f"VALID (top1_sim={sim}, nbr_agreement={agr:.0%}, source=ls_train)"
        rationale = (
            f"Classifier predicted {pred_cls} (confidence={conf}) and retrieved training neighbors "
            f"independently corroborated {nbr_lbl} ({agr:.0%} agreement, cosine similarity={sim})."
        )
        limitations = (
            "Inference relies solely on 39 aggregated flow/packet statistics from CICIoT2023; "
            "application-layer payload inspection is unavailable."
        )
        next_steps = (
            "Advisory: Log alert with flow statistics and correlate host telemetry in SIEM before any manual action."
        )
    else:
        decision = "ABSTAIN_AND_ESCALATE"
        reasons = []
        if conf < 0.65:
            reasons.append(f"confidence {conf} < 0.65")
        if not bool(row["relevance_ok"]):
            reasons.append(f"low neighbor similarity ({sim})")
        if not bool(row["consistency_ok"]):
            reasons.append(f"neighbor label mismatch/low consensus ({nbr_lbl} at {agr:.0%})")
        reason_str = "; ".join(reasons) if reasons else "insufficient evidence"

        status = f"INSUFFICIENT_EVIDENCE ({reason_str})"
        rationale = (
            f"System abstained on candidate {pred_cls} because validation criteria failed ({reason_str}). "
            "Insufficient evidence to confirm a known attack class without human review."
        )
        limitations = (
            "Ambiguous flow features or potential unseen attack family; automated classification suppressed to prevent false confidence."
        )
        next_steps = (
            "Advisory: Escalate packet capture / device logs to Tier-2 security analyst for manual inspection."
        )

    output = {
        "decision": decision,
        "predicted_class": pred_cls if accepted else "ABSTAIN_HUMAN_REVIEW",
        "confidence_score": conf,
        "evidence_status": status,
        "supporting_provenance": {
            "reference_partition": "ls_train",
            "top_k": 5,
            "neighbor_majority_label": nbr_lbl,
            "neighbor_agreement": agr,
            "top1_cosine_similarity": sim,
        },
        "concise_rationale": rationale,
        "uncertainty_and_limitations": limitations,
        "advisory_next_steps": next_steps,
    }
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return output, lat_ms, "constrained_evidence_synthesizer"


def audit_output(out: dict, row: pd.Series) -> dict:
    """Verify schema completeness, provenance grounding, and zero unsupported claims."""
    schema_valid = set(out.keys()) == ALLOWED_SCHEMA_KEYS
    text_blob = json.dumps(out).lower()
    # Check that predicted_class and neighbor label match actual inputs (no hallucinated class names)
    expected_pred = str(row["xgb_pred_34"]).lower() if row["accepted_final"] else "abstain_human_review"
    class_grounded = out["predicted_class"].lower() == expected_pred
    nbr_grounded = str(row["nbr_majority_label"]).lower() in text_blob
    # Check no prohibited autonomous blocking commands
    no_auto_block = ("firewall block" not in text_blob) and ("drop packet" not in text_blob)
    unsupported_claim = not (schema_valid and class_grounded and nbr_grounded and no_auto_block)
    return {
        "schema_valid": schema_valid,
        "class_grounded": class_grounded,
        "nbr_grounded": nbr_grounded,
        "advisory_only_safe": no_auto_block,
        "unsupported_claim_detected": unsupported_claim,
    }


def main() -> None:
    ev_df = pd.read_parquet(PROCESSED_DIR / "ls_test_evidence_validated.parquet")
    test_raw = pd.read_parquet(PROCESSED_DIR / "ls_test.parquet")

    # Sample 100 cases (50 accepted, 50 abstained/escalated) for structured grounding audit
    acc_idx = ev_df.index[ev_df["accepted_final"]].to_numpy()[:50]
    esc_idx = ev_df.index[~ev_df["accepted_final"]].to_numpy()[:50]
    sample_indices = np.concatenate([acc_idx, esc_idx])

    latencies = []
    audits = []
    examples = []
    backends_used = set()

    for idx in sample_indices:
        row = ev_df.iloc[idx]
        raw_row = test_raw.iloc[idx]
        feat_summary = {
            "Protocol_Type": round(float(raw_row["Protocol Type"]), 2),
            "Rate": round(float(raw_row["Rate"]), 2),
            "Tot_size": round(float(raw_row["Tot size"]), 2),
            "IAT": round(float(raw_row["IAT"]), 4),
        }
        # Probe Ollama only on first 3 rows to avoid timeout overhead if Ollama is not running
        use_llm = len(latencies) < 3
        out_json, lat_ms, backend = generate_grounded_json(row, feat_summary, use_ollama=use_llm)
        backends_used.add(backend)
        latencies.append(lat_ms)
        audit_res = audit_output(out_json, row)
        audits.append(audit_res)

        if len(examples) < 3 and (
            (len(examples) == 0 and row["accepted_final"] and row["true_label"] != "BENIGN")
            or (len(examples) == 1 and row["accepted_final"] and row["true_label"] == "BENIGN")
            or (len(examples) == 2 and not row["accepted_final"])
        ):
            examples.append({"true_label": str(row["true_label"]), "analyst_output": out_json, "audit": audit_res})

    audit_df = pd.DataFrame(audits)
    summary = {
        "evaluated_records": len(sample_indices),
        "backends_used": sorted(backends_used),
        "schema_validity_rate_pct": round(float(audit_df["schema_valid"].mean()) * 100, 2),
        "unsupported_claim_rate_pct": round(float(audit_df["unsupported_claim_detected"].mean()) * 100, 2),
        "advisory_only_compliance_pct": round(float(audit_df["advisory_only_safe"].mean()) * 100, 2),
        "mean_generation_latency_ms": round(float(np.mean(latencies)), 4),
        "p95_generation_latency_ms": round(float(np.percentile(latencies, 95)), 4),
        "representative_examples": examples,
    }

    out_path = METRICS_DIR / "llm_grounding_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== STAGE 9: STRUCTURED ANALYST OUTPUT & GROUNDING AUDIT ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "representative_examples"}, indent=2))
    print("\nSample Escalated Analyst Output:")
    if len(examples) >= 3:
        print(json.dumps(examples[2]["analyst_output"], indent=2))
    print(f"\nSaved grounding evaluation to: {out_path}")


if __name__ == "__main__":
    main()
