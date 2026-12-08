"""
AEGIS-HIA Deterministic Fallback Engine (Layer 3 Safety Net).

If BOTH Groq and Google Gemini are unreachable, rate-limited, or time out during a live demo,
this module ensures custom scenarios, Chronicle memos, chat, and 3D graph explanations still
execute cleanly using deterministic extraction + your real MathAndMLEngine + trained ML models.
"""
import re
from typing import Any, Dict, List, Optional


def _extract_percentage(text: str, default: float = 75.0) -> float:
    m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", text)
    if m:
        val = float(m.group(1))
        if 5.0 <= val <= 100.0:
            return round(val, 1)
    return default


def _extract_headcount(text: str, default: int = 1000) -> int:
    # Look for numbers like 18,000 or 40000 near people/students/workers/users/submissions
    m = re.search(
        r"(\d{1,3}(?:,\d{3})+|\d{3,7})\s*(?:students|workers|users|applicants|citizens|submissions|graduates|patients|people|customers)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return max(10, int(m.group(1).replace(",", "")))
    return default


def _detect_sector(t: str) -> str:
    if any(w in t for w in ("resume", "hiring", "recruitment", "placement", "ats", "worker", "gig", "employee", "hr")):
        return "Recruitment & HR"
    if any(w in t for w in ("loan", "credit", "upi", "bank", "lending", "fraud", "fintech", "insurance", "finance")):
        return "Finance & Insurance"
    if any(w in t for w in ("scholarship", "welfare", "dbt", "e-kyc", "government", "public", "citizen", "aadhaar")):
        return "Public Administration"
    if any(w in t for w in ("student", "hackathon", "exam", "grade", "grading", "university", "college", "school", "education")):
        return "Education"
    if any(w in t for w in ("hospital", "patient", "medical", "health", "clinical", "diagnosis")):
        return "Healthcare"
    return "Software & IT"


def heuristic_extract_scenario(
    scenario_text: str,
    user_context: Optional[Dict[str, Any]] = None,
    edge_causes: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Deterministic fallback for SENTINEL when both cloud LLM providers are unavailable."""
    raw = (scenario_text or "").strip()
    t = raw.lower()
    uctx = user_context or {}

    sector = _detect_sector(t)
    ai_pct = _extract_percentage(raw, default=80.0 if ("autonomous" in t or "automated" in t) else 65.0)
    human_pct = 0.0 if ("zero human" in t or "no human" in t or "without human" in t) else round(max(5.0, (100.0 - ai_pct) * 0.4), 1)
    collab_pct = round(max(0.0, 100.0 - ai_pct - human_pct), 1)
    exposure = int(uctx.get("exposure_count") or _extract_headcount(raw, default=1000))

    no_oversight = any(p in t for p in ("no human", "zero human", "without human", "unsupervised", "autonomous"))
    no_appeal = any(p in t for p in ("no appeal", "without appeal", "no recourse", "no grievance", "disqualif"))
    no_transparency = any(p in t for p in ("no explanation", "without explanation", "no transparency", "silently", "opaque", "black box"))
    no_fallback = any(p in t for p in ("no fallback", "without a fallback", "without fallback"))
    no_monitoring = any(p in t for p in ("no monitoring", "without monitoring", "unverified"))

    if any(w in t for w in ("cost", "cheap", "budget")):
        benefit_cat = "COST_REDUCTION"
    elif any(w in t for w in ("access", "rural", "inclusion")):
        benefit_cat = "ACCESSIBILITY"
    elif any(w in t for w in ("accurate", "accuracy", "fraud", "detect")):
        benefit_cat = "ACCURACY"
    else:
        benefit_cat = "REDUCED_PROCESSING_TIME"

    scope_lvl = 5 if exposure >= 10000 else (4 if exposure >= 1000 else 3)
    rev_lvl = 5 if (no_appeal or "permanent" in t or "freeze" in t or "lock" in t) else 4
    dur_lvl = 4 if (no_fallback or "month" in t or "year" in t) else 3

    harms: List[Dict[str, Any]] = [
        {
            "harm_category": "UNJUSTIFIED_AUTOMATED_DECISION",
            "confirmation_status": "CONFIRMED",
            "evidence_note": "Extracted deterministically from automated high-impact decision workflow.",
            "levels": {"Nature": 4, "Magnitude": 4, "Scope": scope_lvl, "Duration": dur_lvl, "Reversibility": rev_lvl},
        }
    ]
    if any(w in t for w in ("bias", "tier-2", "tier-3", "rural", "location", "discriminat", "gender", "minority")):
        harms.append({
            "harm_category": "DISCRIMINATION",
            "confirmation_status": "CONFIRMED",
            "evidence_note": "Text indicates disparate impact across demographic or regional subgroups.",
            "levels": {"Nature": 4, "Magnitude": 4, "Scope": scope_lvl, "Duration": 4, "Reversibility": rev_lvl},
        })
    if no_appeal:
        harms.append({
            "harm_category": "DENIAL_OF_APPEAL",
            "confirmation_status": "CONFIRMED",
            "evidence_note": "Affected individuals lack a human grievance or appeal channel.",
            "levels": {"Nature": 4, "Magnitude": 3, "Scope": scope_lvl, "Duration": dur_lvl, "Reversibility": 5},
        })
    if no_transparency:
        harms.append({
            "harm_category": "LACK_OF_TRANSPARENCY",
            "confirmation_status": "CONFIRMED",
            "evidence_note": "Decisions are issued silently without user-facing explanations.",
            "levels": {"Nature": 3, "Magnitude": 3, "Scope": scope_lvl, "Duration": 3, "Reversibility": 4},
        })
    if any(w in t for w in ("biometric", "ekyc", "e-kyc", "data", "leak", "privacy", "surveillance")):
        harms.append({
            "harm_category": "UNAUTHORIZED_DATA_COLLECTION",
            "confirmation_status": "SUSPECTED",
            "evidence_note": "Sensitive personal or biometric records processed under automated pipeline.",
            "levels": {"Nature": 4, "Magnitude": 3, "Scope": scope_lvl, "Duration": 4, "Reversibility": 4},
        })

    words = [w for w in re.sub(r"[^A-Za-z0-9\s-]", "", raw).split()[:7]]
    title = (" ".join(words) + " Audit") if words else "AI Deployment Governance Audit"

    return {
        "scenario_title": title[:64],
        "context_summary": raw[:240],
        "benefit_category": benefit_cat,
        "knobs": {
            "Field": sector,
            "AI_Capability_Level": "FOUNDATION_MODEL_BASED" if ("llm" in t or "agent" in t) else "ADVANCED_ML",
            "AI_Only_Work_Percentage": ai_pct,
            "Human_Only_Work_Percentage": human_pct,
            "Collaborative_Work_Percentage": collab_pct,
            "Actual_Replacement_Percentage": round(ai_pct * 0.65, 1),
            "AI_Accuracy": 0.82,
            "Exposure_Count": exposure,
            "Human_Oversight_Level": "NONE" if no_oversight else "ON_REQUEST",
            "Independent_Audit": "NO",
            "Privacy_Safeguards": "BASIC",
            "Security_Controls": "BASIC",
            "Transparency_Mechanism": "NONE" if no_transparency else "NOTICE_ONLY",
            "Human_Appeal_Mechanism": "NONE" if no_appeal else "LIMITED",
            "Continuous_Monitoring": "NO" if no_monitoring else "YES",
            "Fallback_Mechanism": "NO" if no_fallback else "YES",
            "Data_Sensitivity_Class": "CRITICAL" if ("biometric" in t or "health" in t or "loan" in t) else "HIGH",
            "Decision_Stakes_Level": "HIGH",
            "Population_Vulnerability_Level": "HIGH" if any(w in t for w in ("student", "rural", "gig", "welfare", "child", "patient")) else "MEDIUM",
        },
        "harms": harms,
    }


def heuristic_auditor_mitigations(clean_knobs: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic fallback for AEGIS-AUDITOR."""
    ai_pct = float(clean_knobs.get("AI_Only_Work_Percentage") or 70.0)
    new_ai = min(ai_pct, 35.0)
    rem = round(100.0 - new_ai, 1)
    mit_knobs = {
        "AI_Only_Work_Percentage": new_ai,
        "Human_Only_Work_Percentage": round(rem * 0.35, 1),
        "Collaborative_Work_Percentage": round(rem * 0.65, 1),
        "Actual_Replacement_Percentage": round(new_ai * 0.5, 1),
        "Human_Oversight_Level": "HUMAN_IN_LOOP",
        "Independent_Audit": "YES",
        "Privacy_Safeguards": "STRONG",
        "Security_Controls": "STRONG",
        "Transparency_Mechanism": "EXPLANATION_AVAILABLE",
        "Human_Appeal_Mechanism": "FULL",
        "Continuous_Monitoring": "YES",
        "Fallback_Mechanism": "YES",
    }
    mitigations = [
        {
            "control": "Mandatory Human-in-the-Loop Escalation Gate",
            "knob_changed": "Human_Oversight_Level",
            "target_value": "HUMAN_IN_LOOP",
            "harness_reference": "EU AI Act Art. 14 · India MeitY Sutra 4",
            "rationale": "Requires human sign-off on adverse or edge-case decisions before execution.",
        },
        {
            "control": "Accessible Citizen/User Appeal & Reversal Workflow",
            "knob_changed": "Human_Appeal_Mechanism",
            "target_value": "FULL",
            "harness_reference": "India MeitY Grievance Redressal · EU AI Act Art. 86",
            "rationale": "Restores reversibility by allowing affected individuals to contest automated rejections.",
        },
        {
            "control": "Deterministic Fallback & Continuous Drift Telemetry",
            "knob_changed": "Fallback_Mechanism",
            "target_value": "YES",
            "harness_reference": "ISO/IEC 42001 A.9 · OWASP Agentic ASI08",
            "rationale": "Prevents cascading failures and limits incident duration via automated rollback.",
        },
    ]
    return {
        "audit_passed": True,
        "mismatch_reason": "",
        "proposed_override_harms": [],
        "mitigated_knobs": mit_knobs,
        "mitigations": mitigations,
    }


def synthesize_chronicle_brief(
    scenario_title: str,
    context_summary: str,
    simulation_result: Dict[str, Any],
    mitigations: List[Dict[str, Any]],
    appeal_status: str = "AUTO_VERIFIED",
) -> Dict[str, Any]:
    """Deterministic Chronicle synthesis grounded 100% in simulation_result numbers."""
    base = simulation_result.get("baseline") or {}
    mit = simulation_result.get("mitigated") or {}
    delta = simulation_result.get("delta") or {}
    esc = simulation_result.get("escalation_analysis") or {}
    band = simulation_result.get("sensitivity_band") or {}

    h0 = base.get("rubric_h_eff", 0.0)
    h1 = mit.get("rubric_h_eff", 0.0)
    h_arch = base.get("h_arch", h0)
    h_edge = base.get("h_edge", 0.0)
    u0 = (base.get("utility") or {}).get("utility", 0.0)
    u1 = (mit.get("utility") or {}).get("utility", 0.0)
    b0 = (base.get("utility") or {}).get("benefit_raw", 0.0)
    b1 = (mit.get("utility") or {}).get("benefit_raw", 0.0)
    tier0 = (base.get("clearance") or {}).get("display", "TIER 3 · HITL HOLD")
    tier1 = (mit.get("clearance") or {}).get("display", "TIER 2 · GUARDRAILED")
    red_pct = delta.get("risk_reduction_pct", 0.0)
    esc_pct = esc.get("percentage", 0.0)
    fix = (esc.get("fastest_single_knob_fix") or {}).get("label", "Upgrade Human Oversight to HUMAN_IN_LOOP")

    harm_cats = [h.get("harm_category", "AUTOMATED_HARM") for h in (base.get("harm_trace") or [])]
    edge_labels = [e.get("label", "") for e in (base.get("edge_trace") or [])]
    edge_note = (
        f" Operational edge cases ({', '.join(edge_labels)}) add H_edge = {h_edge:.4f} on top of architectural harm H_arch = {h_arch:.4f}."
        if edge_labels
        else f" Risk is driven primarily by architectural design (H_arch = {h_arch:.4f}) rather than external edge-case triggers."
    )

    h_band = band.get("h_eff") or {}
    band_str = (
        f" Within +/-1-level sensitivity bounds [{h_band.get('low', h1):.4f}, {h_band.get('high', h1):.4f}], "
        if h_band
        else " "
    )

    actions = [
        f"{m.get('control')} ({m.get('harness_reference', 'NIST AI RMF / ISO 42001')}): {m.get('rationale')}"
        for m in mitigations[:3]
    ] or [
        "Enforce Human-in-the-Loop review for high-stakes decisions (EU AI Act Art. 14 · India MeitY).",
        "Deploy full user appeal and explanation workflows (NIST AI RMF Manage · EU AI Act Art. 13).",
        "Enable continuous monitoring and deterministic fallback rollbacks (ISO/IEC 42001 A.9 · OWASP ASI08).",
    ]

    return {
        "headline": f"{tier0} -> {tier1}: Mitigations cut effective harm by {red_pct:.1f}%",
        "verdict_summary": (
            f"Baseline deployment '{scenario_title}' scores H_eff = {h0:.4f} and Utility U = {u0:+.4f} ({tier0}). "
            f"Applying governance safeguards reduces H_eff to {h1:.4f} and shifts net societal utility to U = {u1:+.4f} ({tier1})."
        ),
        "harm_analysis": (
            f"Primary harm vectors identified: {', '.join(harm_cats) or 'UNJUSTIFIED_AUTOMATED_DECISION'}, compounded via "
            f"Quadratic Power Mean (q=2) and Noisy-OR to H_eff = {h0:.4f}.{edge_note}"
        ),
        "benefit_analysis": (
            f"Baseline operational gain is {b0:.1f} (normalized B_norm = {(base.get('utility') or {}).get('benefit_norm', 0.0):.4f}), "
            f"capturing throughput, consistency, and administrative efficiency; post-mitigation benefit stabilizes at {b1:.1f} "
            f"while preserving human accountability."
        ),
        "future_probable_harms": [
            {
                "risk_title": "Silent Sub-Cohort Exclusion & Proxy Drift",
                "mechanism": "Unmonitored threshold rules gradually amplify false-negative rejections on minority or rural subgroups.",
                "early_warning_signal": "Demographic false-rejection parity gap exceeding 5% across weekly audit windows.",
            },
            {
                "risk_title": "Human Reviewer Automation Bias",
                "mechanism": "Without explanation interfaces, human operators rubber-stamp AI flags without independent verification.",
                "early_warning_signal": "Human override rate dropping below 2% on flagged high-stakes cases (OWASP ASI09).",
            },
        ],
        "escalation_interpretation": (
            f"Logistic crisis model estimates P(S >= 0.60) = {esc_pct:.1f}% ({esc.get('risk_band', 'ELEVATED')}). "
            f"Highest-leverage single intervention: {fix}."
        ),
        "tradeoff_analysis": (
            f"Counterfactual delta yields Delta H = {delta.get('delta_h', 0.0):+.4f} and Delta U = {delta.get('delta_u', 0.0):+.4f} "
            f"(Efficiency Ratio = {delta.get('mitigation_efficiency_ratio', 0.0):.2f}).{band_str}"
            f"{'Net Pareto improvement achieved.' if delta.get('pareto_improved') else 'Safeguards trade minor throughput for major harm reduction.'}"
        ),
        "recommended_actions": actions,
    }


def synthesize_chronicle_chat(message: str, context_stats: Dict[str, Any]) -> Dict[str, Any]:
    sim = context_stats.get("simulation") or context_stats
    base = sim.get("baseline") or {}
    mit = sim.get("mitigated") or {}
    delta = sim.get("delta") or {}
    h0 = base.get("rubric_h_eff")
    h1 = mit.get("rubric_h_eff")
    u0 = (base.get("utility") or {}).get("utility")
    u1 = (mit.get("utility") or {}).get("utility")

    if h0 is not None and h1 is not None:
        reply = (
            f"Based on the active deterministic telemetry: baseline H_eff is {h0:.4f} (U = {u0:+.4f}), "
            f"and post-mitigation H_eff drops to {h1:.4f} (U = {u1:+.4f}, Delta H = {delta.get('delta_h', 0.0):+.4f}). "
            f"All severity scores use the q=2 Quadratic Power Mean compounded via Noisy-OR, completely independent of LLM arithmetic."
        )
        cited = [f"H_eff_base={h0:.4f}", f"H_eff_mit={h1:.4f}", f"U_mit={u1:+.4f}"]
    else:
        reply = (
            "Run or select an audit scenario first so I can cite exact H_eff, Utility U, and ML ensemble telemetry from your active session."
        )
        cited = []
    return {
        "reply": reply,
        "cited_metrics": cited,
        "suggested_followups": [
            "Why did H_eff change after mitigation?",
            "Which global governance harness applies most here?",
        ],
    }


def synthesize_graph_explanation(scenario_title: str, surface_data: Dict[str, Any]) -> Dict[str, Any]:
    z_u = surface_data.get("z_utility") or [[0.0]]
    z_h = surface_data.get("z_harm") or [[0.0]]
    u_min = min(min(r) for r in z_u)
    u_max = max(max(r) for r in z_u)
    h_min = min(min(r) for r in z_h)
    h_max = max(max(r) for r in z_h)
    return {
        "what_mesh_represents": f"3D risk-utility topology for '{scenario_title}' across AI-Only Work % (X) and Human Oversight Tier (Y), spanning Utility U in [{u_min:+.3f}, {u_max:+.3f}] and Harm H_eff in [{h_min:.3f}, {h_max:.3f}].",
        "why_downhill": f"Utility drops toward {u_min:+.3f} when high AI-Only automation combines with NONE oversight, pushing H_eff up to {h_max:.3f}.",
        "why_uphill": f"Utility peaks near {u_max:+.3f} in the collaborative HUMAN_ON_LOOP / HUMAN_IN_LOOP zone where convex harm penalties stay suppressed.",
        "how_to_improve": "Cap AI-Only Work around 25%–40% and enforce HUMAN_IN_LOOP with FULL appeal and fallback controls.",
    }