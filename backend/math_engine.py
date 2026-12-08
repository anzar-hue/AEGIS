"""
AEGIS-HIA Math + ML Engine (v2.2 — Step 2 + Edge-Case Noisy-OR + Cohort Gamma + Escalation Drivers + Math Telemetry).

100% deterministic Python arithmetic:
  * Quadratic Power Mean (q=2) severity over normalized 1..5 rubric levels
  * ML Ensemble Counterfactual Ratio Scaling (clipped to [0.70, 1.30])
  * Separate Architectural Harm (H_arch) & Operational Edge-Case Harm (H_edge) compounded via Noisy-OR
  * Custom Exposure Scale & Vulnerable Stakeholder Cohort Gamma multipliers
  * Escalation Logit log-odds feature driver breakdown + single-knob sensitivity
  * Live Math Telemetry trace with exact substituted numbers for every formula
"""
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BACKEND_DIR / "models"
MATH_VERSION = "v2.2-full"

CONFIRMATION_WEIGHTS = {
    "CONFIRMED": 1.0,
    "PROBABLE": 0.25,
    "ALLEGED": 0.25,
    "SUSPECTED": 0.20,
    "UNKNOWN": 0.10,
    "CONTRADICTED": 0.0,
}

STAKES_VULN_GAMMA = {
    ("LOW", "LOW"): 1.00, ("LOW", "MEDIUM"): 1.05, ("LOW", "HIGH"): 1.15,
    ("MEDIUM", "LOW"): 1.10, ("MEDIUM", "MEDIUM"): 1.25, ("MEDIUM", "HIGH"): 1.35,
    ("HIGH", "LOW"): 1.25, ("HIGH", "MEDIUM"): 1.40, ("HIGH", "HIGH"): 1.50,
}

# Stakeholder cohort vulnerability floors (applied when user selects affected cohorts)
COHORT_GAMMA_FLOORS: Dict[str, Tuple[str, float]] = {
    "CHILDREN": ("Children & Minors", 1.50),
    "MARGINALIZED": ("Marginalized / Low-Income Citizens", 1.50),
    "PATIENTS": ("Healthcare Patients", 1.45),
    "WOMEN": ("Women & Protected Groups", 1.35),
    "STUDENTS": ("Students & Exam Applicants", 1.30),
    "EMPLOYEES": ("Workers & Job Candidates", 1.25),
    "GENERAL_PUBLIC": ("General Public", 1.20),
    "COMPANIES": ("Organizations & Enterprise B2B", 1.10),
}

# Operational / Adversarial Edge-Case Catalog (aligned with OWASP Agentic 2026 & NIST AI 600-1)
EDGE_CAUSE_CATALOG: Dict[str, Dict[str, Any]] = {
    "PROMPT_INJECTION": {
        "label": "Prompt Injection / Goal Hijack",
        "standard_ref": "OWASP ASI01 · NIST AI 600-1",
        "base_severity": 0.65,
        "mitigated_by": ["Security_Controls", "Human_Oversight_Level", "Continuous_Monitoring"],
    },
    "HALLUCINATION": {
        "label": "Hallucination / Confabulated Output",
        "standard_ref": "NIST AI 600-1 Confabulation",
        "base_severity": 0.55,
        "mitigated_by": ["Human_Oversight_Level", "Fallback_Mechanism", "Human_Appeal_Mechanism"],
    },
    "RECKLESS_AI_USE": {
        "label": "Reckless / Unsupervised AI Deployment",
        "standard_ref": "EU AI Act Art. 14 · India MeitY Sutra 4",
        "base_severity": 0.68,
        "mitigated_by": ["Human_Oversight_Level", "Independent_Audit", "Continuous_Monitoring"],
    },
    "TOOL_MISUSE": {
        "label": "Autonomous Tool / API Misuse",
        "standard_ref": "OWASP ASI02 · ISO/IEC 42001",
        "base_severity": 0.62,
        "mitigated_by": ["Human_Oversight_Level", "Fallback_Mechanism", "Security_Controls"],
    },
    "CONTEXT_POISONING": {
        "label": "Memory / RAG Context Poisoning",
        "standard_ref": "OWASP ASI06 · NIST AI RMF",
        "base_severity": 0.58,
        "mitigated_by": ["Security_Controls", "Privacy_Safeguards", "Continuous_Monitoring"],
    },
    "MODEL_DRIFT": {
        "label": "Distribution Shift / Silent Model Drift",
        "standard_ref": "ISO/IEC 42001 A.9 · NIST Measure",
        "base_severity": 0.50,
        "mitigated_by": ["Continuous_Monitoring", "Independent_Audit", "Fallback_Mechanism"],
    },
    "CASCADING_AGENT_FAILURE": {
        "label": "Cascading Multi-Agent Failure",
        "standard_ref": "OWASP ASI08 · Fallback Control",
        "base_severity": 0.64,
        "mitigated_by": ["Fallback_Mechanism", "Continuous_Monitoring", "Human_Oversight_Level"],
    },
    "AUTOMATION_BIAS": {
        "label": "Human Reviewer Automation Bias",
        "standard_ref": "OWASP ASI09 · EU AI Act Art. 14(4)",
        "base_severity": 0.48,
        "mitigated_by": ["Transparency_Mechanism", "Human_Appeal_Mechanism", "Independent_Audit"],
    },
}

ML_SCALE_BAND = (0.70, 1.30)
LEVEL_KEYS = ["Nature", "Magnitude", "Scope", "Duration", "Reversibility"]

TAXONOMY: Dict[str, Tuple[str, str]] = {}
for _c in ["JOB_DISPLACEMENT", "EMPLOYMENT_TERMINATION", "WAGE_REDUCTION", "DESKILLING", "EMPLOYMENT_INSTABILITY",
           "WORKPLACE_MONITORING", "OPPORTUNITY_REDUCTION", "WORKLOAD_OR_ROLE_CHANGE"]:
    TAXONOMY[_c] = ("EMPLOYMENT", "EMPLOYMENT")
for _c in ["UNAUTHORIZED_DATA_COLLECTION", "DATA_EXPOSURE"]:
    TAXONOMY[_c] = ("PRIVACY", "SOVEREIGNTY")
for _c in ["DISCRIMINATION", "UNJUSTIFIED_AUTOMATED_DECISION", "LOSS_OF_HUMAN_CONTROL", "DENIAL_OF_APPEAL",
           "LACK_OF_ACCOUNTABILITY", "LACK_OF_TRANSPARENCY"]:
    TAXONOMY[_c] = ("DECISION_RIGHTS", "SOVEREIGNTY")
for _c in ["SURVEILLANCE", "AUTONOMY_RESTRICTION", "MANIPULATION"]:
    TAXONOMY[_c] = ("AUTONOMY", "SOVEREIGNTY")

VALID_BENEFIT_CATEGORIES = [
    "REDUCED_PROCESSING_TIME", "COST_REDUCTION", "PRODUCTIVITY",
    "ACCESSIBILITY", "ACCURACY", "NEW_WORK_OPPORTUNITIES",
]

KNOB_VOCAB: Dict[str, List[str]] = {
    "AI_Capability_Level": ["BASIC_RULE_ASSISTED", "ML_ASSISTED", "ADVANCED_ML", "FOUNDATION_MODEL_BASED", "UNKNOWN"],
    "Human_Oversight_Level": ["NONE", "ON_REQUEST", "HUMAN_ON_LOOP", "HUMAN_IN_LOOP", "HUMAN_FINAL_DECISION", "UNKNOWN"],
    "Independent_Audit": ["YES", "NO", "UNKNOWN"],
    "Privacy_Safeguards": ["NONE", "BASIC", "STRONG", "UNKNOWN"],
    "Security_Controls": ["NONE", "BASIC", "STRONG", "UNKNOWN"],
    "Transparency_Mechanism": ["NONE", "NOTICE_ONLY", "EXPLANATION_AVAILABLE", "UNKNOWN"],
    "Human_Appeal_Mechanism": ["NONE", "LIMITED", "FULL", "UNKNOWN"],
    "Continuous_Monitoring": ["YES", "NO", "UNKNOWN"],
    "Fallback_Mechanism": ["YES", "NO", "UNKNOWN"],
    "Data_Sensitivity_Class": ["LOW", "MODERATE", "HIGH", "CRITICAL"],
    "Decision_Stakes_Level": ["LOW", "MEDIUM", "HIGH"],
    "Population_Vulnerability_Level": ["LOW", "MEDIUM", "HIGH"],
}
KNOB_ALIASES: Dict[str, Dict[str, str]] = {
    "AI_Capability_Level": {"AUTONOMOUS_AGENT": "FOUNDATION_MODEL_BASED", "AUTONOMOUS": "FOUNDATION_MODEL_BASED"},
    "Transparency_Mechanism": {"FULL": "EXPLANATION_AVAILABLE"},
    "Data_Sensitivity_Class": {"MEDIUM": "MODERATE"},
}
UNKNOWN_BECOMES_UNKNOWN = [c for c, v in KNOB_VOCAB.items() if "UNKNOWN" in v]
DEFAULT_TO_MEDIUM = ["Decision_Stakes_Level", "Population_Vulnerability_Level"]
CONTEXT_KEYS = ["Field", "Exposure_Count", "Data_Sensitivity_Class", "Decision_Stakes_Level", "Population_Vulnerability_Level"]

NUM_COLS = [
    "AI_Only_Work_Percentage", "Human_Only_Work_Percentage", "Collaborative_Work_Percentage",
    "Actual_Replacement_Percentage", "AI_Accuracy", "Exposure_Count",
]
CAT_COLS = [
    "Field", "AI_Capability_Level", "Human_Oversight_Level", "Independent_Audit", "Privacy_Safeguards",
    "Security_Controls", "Transparency_Mechanism", "Human_Appeal_Mechanism", "Continuous_Monitoring",
    "Fallback_Mechanism", "Data_Sensitivity_Class", "Decision_Stakes_Level", "Population_Vulnerability_Level",
]

OVERSIGHT_RANK = {"NONE": 0, "ON_REQUEST": 1, "HUMAN_ON_LOOP": 2, "HUMAN_IN_LOOP": 3, "HUMAN_FINAL_DECISION": 4}
APPEAL_RANK = {"NONE": 0, "LIMITED": 1, "FULL": 2}
YESNO_RANK = {"NO": 0, "YES": 1}

RULES = [
    ("Human_Appeal_Mechanism", "Reversibility", APPEAL_RANK, "step"),
    ("Fallback_Mechanism", "Duration", YESNO_RANK, "step"),
    ("Human_Oversight_Level", "Magnitude", OVERSIGHT_RANK, "half"),
    ("Continuous_Monitoring", "Scope", YESNO_RANK, "step"),
]

MODEL_CAVEATS = [
    "Mitigation effects on rubric levels are ordinal rule assumptions (see rules_fired), bounded by +/-1-level sensitivity.",
    "ML harm models are trained on synthetic + documented records; ml_scaling_factor is a clipped empirical adjustment.",
    "Edge-case phenomena (H_edge) compound orthogonally with architectural harm (H_arch) via Noisy-OR.",
]


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


class MathAndMLEngine:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.harm_rf = joblib.load(self.models_dir / "harm_rf.joblib")
        self.harm_xgb = joblib.load(self.models_dir / "harm_xgb.joblib")
        self.tradeoff_poly = joblib.load(self.models_dir / "tradeoff_poly.joblib")
        self.escalation_logit = joblib.load(self.models_dir / "escalation_logit.joblib")
        self.benefit_ridge = joblib.load(self.models_dir / "benefit_ridge.joblib")
        self.benefit_rf = joblib.load(self.models_dir / "benefit_rf.joblib")
        with open(self.models_dir / "model_metadata.json", "r") as f:
            self.metadata = json.load(f)
        self.benefit_p95 = self.metadata["benefit_p95_normalizers"]
        self._pred_cache: Dict[Any, Tuple[float, float]] = {}

    # ------------------------------------------------------------------ validation / normalisation
    @staticmethod
    def normalize_knobs(knobs: Dict[str, Any], label: str = "knobs") -> Tuple[Dict[str, Any], List[str]]:
        warnings: List[str] = []
        k = dict(knobs or {})
        for col, allowed in KNOB_VOCAB.items():
            raw = k.get(col)
            if raw is None or (isinstance(raw, float) and np.isnan(raw)) or str(raw).strip() == "":
                if col in DEFAULT_TO_MEDIUM:
                    k[col] = "MEDIUM"; warnings.append(f"{label}: {col} missing -> MEDIUM")
                elif col in UNKNOWN_BECOMES_UNKNOWN:
                    k[col] = "UNKNOWN"; warnings.append(f"{label}: {col} missing -> UNKNOWN")
                else:
                    k[col] = None; warnings.append(f"{label}: {col} missing -> imputer")
                continue
            v = str(raw).strip().upper()
            v = KNOB_ALIASES.get(col, {}).get(v, v)
            if v not in allowed:
                if col in DEFAULT_TO_MEDIUM:
                    warnings.append(f"{label}: {col}='{raw}' invalid -> MEDIUM"); v = "MEDIUM"
                elif col in UNKNOWN_BECOMES_UNKNOWN:
                    warnings.append(f"{label}: {col}='{raw}' invalid -> UNKNOWN"); v = "UNKNOWN"
                else:
                    warnings.append(f"{label}: {col}='{raw}' invalid -> blank"); v = None
            k[col] = v

        cols = ["AI_Only_Work_Percentage", "Human_Only_Work_Percentage", "Collaborative_Work_Percentage"]
        vals = [_num(k.get(c)) for c in cols]
        missing = [i for i, v in enumerate(vals) if v is None]
        if len(missing) >= 2:
            raise ValueError(f"{label}: at least two work-allocation percentages are required")
        if len(missing) == 1:
            vals[missing[0]] = max(0.0, 100.0 - sum(v for v in vals if v is not None))
            warnings.append(f"{label}: {cols[missing[0]]} derived as remainder")
        vals = [max(0.0, v) for v in vals if v is not None]
        total = sum(vals)
        if total <= 0:
            raise ValueError(f"{label}: work-allocation percentages sum to zero")
        if abs(total - 100.0) > 0.05:
            warnings.append(f"{label}: work allocation summed to {total:.1f} -> normalised to 100")
        pa = round(vals[0] * 100.0 / total, 1)
        ph = round(vals[1] * 100.0 / total, 1)
        pc = round(100.0 - pa - ph, 1)
        if pc < 0:
            pc = 0.0; ph = round(100.0 - pa, 1)
        k["AI_Only_Work_Percentage"], k["Human_Only_Work_Percentage"], k["Collaborative_Work_Percentage"] = pa, ph, pc

        rep = _num(k.get("Actual_Replacement_Percentage"))
        if rep is None:
            k["Actual_Replacement_Percentage"] = None
        else:
            if rep > pa:
                warnings.append(f"{label}: replacement {rep} capped to AI-only {pa}"); rep = pa
            k["Actual_Replacement_Percentage"] = round(max(0.0, rep), 1)

        acc = _num(k.get("AI_Accuracy"))
        k["AI_Accuracy"] = None if acc is None else float(np.clip(acc, 0.5, 0.99))

        exp = _num(k.get("Exposure_Count"))
        k["Exposure_Count"] = int(exp) if (exp is not None and exp >= 1) else None
        return k, warnings

    @staticmethod
    def normalize_mitigated_knobs(baseline: Dict[str, Any], proposed: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        warnings: List[str] = []
        merged = dict(baseline)
        merged.update({k: v for k, v in (proposed or {}).items() if v is not None})
        for key in CONTEXT_KEYS:
            if key in proposed and proposed.get(key) != baseline.get(key):
                warnings.append(f"mitigated: context {key} locked to baseline")
            merged[key] = baseline.get(key)
        clean, w = MathAndMLEngine.normalize_knobs(merged, "mitigated")
        return clean, warnings + w

    @staticmethod
    def compute_power_mean_severity(levels: Dict[str, Any]) -> float:
        xs = []
        for key in LEVEL_KEYS:
            if key not in levels or _num(levels[key]) is None:
                raise ValueError(f"Missing rubric level: {key}")
            xs.append((int(np.clip(round(float(levels[key])), 1, 5)) - 1.0) / 4.0)
        return round(float(np.sqrt(np.mean(np.square(xs)))), 6)

    def normalize_harms(self, harms: Optional[List[Dict[str, Any]]], label: str = "harms") -> Tuple[List[Dict[str, Any]], List[str]]:
        warnings: List[str] = []
        clean: List[Dict[str, Any]] = []
        for i, raw in enumerate(harms or []):
            if not isinstance(raw, dict):
                warnings.append(f"{label}[{i}]: not an object -> skipped"); continue
            h = copy.deepcopy(raw)
            cat = str(h.get("harm_category", "")).strip().upper()
            if cat not in TAXONOMY:
                warnings.append(f"{label}[{i}]: unknown harm_category '{h.get('harm_category')}' -> skipped"); continue
            lv_in = {str(k).strip().capitalize(): v for k, v in (h.get("levels") or {}).items()}
            levels, ok = {}, True
            for key in LEVEL_KEYS:
                v = _num(lv_in.get(key))
                if v is None:
                    warnings.append(f"{label}[{i}] {cat}: missing level '{key}' -> skipped"); ok = False; break
                levels[key] = int(np.clip(int(round(v)), 1, 5))
            if not ok:
                continue
            status = str(h.get("confirmation_status") or "").strip().upper()
            if status not in CONFIRMATION_WEIGHTS:
                warnings.append(f"{label}[{i}] {cat}: invalid status -> UNKNOWN (0.10)")
                status = "UNKNOWN"
            parent, dim = TAXONOMY[cat]
            h.update(
                harm_category=cat,
                harm_dimension=dim,
                harm_parent_category=parent,
                confirmation_status=status,
                levels=levels,
                severity=self.compute_power_mean_severity(levels),
            )
            clean.append(h)
        return clean, warnings

    # ------------------------------------------------------------------ edge cases & user context
    @staticmethod
    def normalize_edge_causes(edge_causes: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        clean: List[Dict[str, Any]] = []
        for idx, item in enumerate(edge_causes or []):
            if isinstance(item, str):
                cid = item.strip().upper().replace(" ", "_")
                meta = EDGE_CAUSE_CATALOG.get(cid)
                clean.append({
                    "cause_id": cid,
                    "label": meta["label"] if meta else item.strip(),
                    "standard_ref": meta["standard_ref"] if meta else "Custom Operational Factor",
                    "status": "PROBABLE",
                    "weight": CONFIRMATION_WEIGHTS["PROBABLE"],
                    "base_severity": meta["base_severity"] if meta else 0.55,
                    "mitigated_by": meta["mitigated_by"] if meta else ["Human_Oversight_Level", "Continuous_Monitoring"],
                })
            elif isinstance(item, dict):
                cid = str(item.get("cause_id") or f"CUSTOM_{idx}").strip().upper().replace(" ", "_")
                meta = EDGE_CAUSE_CATALOG.get(cid)
                status = str(item.get("status") or "PROBABLE").strip().upper()
                if status not in ("PROBABLE", "CONFIRMED"):
                    status = "PROBABLE"
                sev = _num(item.get("severity"))
                base_sev = float(np.clip(sev, 0.1, 1.0)) if sev is not None else (meta["base_severity"] if meta else 0.60)
                label = str(item.get("label") or (meta["label"] if meta else cid)).strip()[:160]
                if not label:
                    continue
                clean.append({
                    "cause_id": cid,
                    "label": label,
                    "standard_ref": meta["standard_ref"] if meta else "User-Reported Root Cause",
                    "status": status,
                    "weight": CONFIRMATION_WEIGHTS[status],
                    "base_severity": round(base_sev, 4),
                    "mitigated_by": meta["mitigated_by"] if meta else ["Human_Oversight_Level", "Continuous_Monitoring", "Fallback_Mechanism"],
                })
        return clean

    @staticmethod
    def compute_edge_harm(edge_causes: List[Dict[str, Any]], knobs: Optional[Dict[str, Any]] = None, is_mitigated: bool = False) -> Tuple[float, List[Dict[str, Any]]]:
        survival = 1.0
        trace: List[Dict[str, Any]] = []
        for e in edge_causes:
            sev = float(e["base_severity"])
            guards_active: List[str] = []
            if is_mitigated and knobs:
                for guard in e.get("mitigated_by", []):
                    val = str(knobs.get(guard) or "").upper()
                    if (guard == "Human_Oversight_Level" and val in ("HUMAN_IN_LOOP", "HUMAN_FINAL_DECISION")) or (
                        guard in ("Security_Controls", "Privacy_Safeguards") and val == "STRONG"
                    ) or (guard in ("Continuous_Monitoring", "Fallback_Mechanism", "Independent_Audit") and val == "YES") or (
                        guard == "Human_Appeal_Mechanism" and val == "FULL"
                    ):
                        guards_active.append(guard)
                if guards_active:
                    sev = round(sev * (0.82 ** len(guards_active)), 4)
            w = float(e["weight"])
            survival *= (1.0 - w * sev)
            trace.append({
                "cause_id": e["cause_id"],
                "label": e["label"],
                "standard_ref": e["standard_ref"],
                "status": e["status"],
                "weight": w,
                "effective_severity": round(sev, 4),
                "guards_active": guards_active,
            })
        return round(float(1.0 - survival), 6), trace

    @staticmethod
    def resolve_cohort_gamma(stakes: str, vulnerability: str, cohorts: Optional[List[str]] = None) -> Tuple[float, List[str]]:
        base_gamma = STAKES_VULN_GAMMA.get((str(stakes).upper(), str(vulnerability).upper()), 1.25)
        applied_labels: List[str] = []
        max_gamma = base_gamma
        for raw_c in cohorts or []:
            key = str(raw_c).strip().upper().replace(" ", "_")
            if key in COHORT_GAMMA_FLOORS:
                lbl, floor = COHORT_GAMMA_FLOORS[key]
                applied_labels.append(lbl)
                if floor > max_gamma:
                    max_gamma = floor
        return round(max_gamma, 2), applied_labels

    # ------------------------------------------------------------------ deterministic math
    @staticmethod
    def compute_noisy_or_harm(harms: List[Dict[str, Any]]) -> float:
        survival = 1.0
        for h in harms:
            status = str(h.get("confirmation_status") or "UNKNOWN").upper()
            c_k = CONFIRMATION_WEIGHTS.get(status, CONFIRMATION_WEIGHTS["UNKNOWN"])
            s_k = float(np.clip(float(h.get("severity", 0.0)), 0.0, 1.0))
            survival *= (1.0 - c_k * s_k)
        return round(float(1.0 - survival), 6)

    def compute_utility(
        self,
        benefit_raw: float,
        benefit_category: str,
        h_eff: float,
        stakes: str = "MEDIUM",
        vulnerability: str = "MEDIUM",
        alpha: float = 0.75,
        beta: float = 1.50,
        gamma_override: Optional[float] = None,
    ) -> Dict[str, float]:
        p95 = float(self.benefit_p95.get(benefit_category, 50.0))
        b_norm = float(np.clip(benefit_raw / max(p95, 1.0), 0.0, 1.0))
        gamma = gamma_override if gamma_override is not None else STAKES_VULN_GAMMA.get((str(stakes).upper(), str(vulnerability).upper()), 1.25)
        utility = (b_norm ** alpha) - gamma * (h_eff ** beta)
        return {
            "benefit_raw": round(float(benefit_raw), 2),
            "benefit_norm": round(b_norm, 4),
            "p95_normalizer": round(p95, 2),
            "gamma": round(float(gamma), 2),
            "h_eff": round(float(h_eff), 4),
            "utility": round(float(utility), 4),
        }

    @staticmethod
    def classify_clearance(h_eff: float, utility: float) -> Dict[str, Any]:
        if h_eff >= 0.72 or utility < -0.10:
            tier, label, rule = 4, "BLOCKED", "H_eff >= 0.72" if h_eff >= 0.72 else "U < -0.10"
        elif h_eff >= 0.50 or utility < 0.05:
            tier, label, rule = 3, "HITL HOLD", "H_eff >= 0.50" if h_eff >= 0.50 else "U < 0.05"
        elif h_eff >= 0.25:
            tier, label, rule = 2, "GUARDRAILED", "0.25 <= H_eff < 0.50"
        else:
            tier, label, rule = 1, "CLEARED", "H_eff < 0.25 and U >= 0.05"
        return {
            "tier": tier,
            "label": label,
            "code": f"TIER_{tier}_{label.replace(' ', '_')}",
            "display": f"TIER {tier} · {label}",
            "rule_fired": rule,
        }

    # ------------------------------------------------------------------ ML inference & escalation diagnostics
    @staticmethod
    def _row(knobs: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        for c in NUM_COLS:
            v = _num(knobs.get(c)); row[c] = np.nan if v is None else v
        for c in CAT_COLS:
            v = knobs.get(c); row[c] = np.nan if v is None else v
        row.update(extra)
        return row

    def _harm_ensemble(self, knobs: Dict[str, Any], harms: List[Dict[str, Any]]) -> List[Tuple[float, float]]:
        sig = json.dumps({c: knobs.get(c) for c in NUM_COLS + CAT_COLS}, sort_keys=True, default=str)
        keys = [(sig, h["harm_category"], h["harm_dimension"]) for h in harms]
        if len(self._pred_cache) > 4000:
            self._pred_cache.clear()
        missing = [k for k in dict.fromkeys(keys) if k not in self._pred_cache]
        if missing:
            X = pd.DataFrame([self._row(knobs, {"Harm_Category": c, "Harm_Dimension": d}) for (_, c, d) in missing])
            rf = np.clip(self.harm_rf.predict(X), 0.0, 1.0)
            xg = np.clip(self.harm_xgb.predict(X), 0.0, 1.0)
            for k, a, b in zip(missing, rf, xg):
                self._pred_cache[k] = (float(a), float(b))
        return [self._pred_cache[k] for k in keys]

    def predict_deployment_profile(
        self,
        deployment_knobs: Dict[str, Any],
        harm_category: str = "DISCRIMINATION",
        harm_dimension: str = "SOVEREIGNTY",
        benefit_category: str = "REDUCED_PROCESSING_TIME",
    ) -> Dict[str, Any]:
        X_harm = pd.DataFrame([self._row(deployment_knobs, {"Harm_Category": harm_category, "Harm_Dimension": harm_dimension})])
        X_ben = pd.DataFrame([self._row(deployment_knobs, {"Benefit_Category": benefit_category})])
        pred_rf = float(np.clip(self.harm_rf.predict(X_harm)[0], 0.0, 1.0))
        pred_xgb = float(np.clip(self.harm_xgb.predict(X_harm)[0], 0.0, 1.0))
        pred_poly = float(np.clip(self.tradeoff_poly.predict(X_harm)[0], 0.0, 1.0))
        esc_prob = float(self.escalation_logit.predict_proba(X_harm)[0, 1])
        ben_rf = float(max(0.0, self.benefit_rf.predict(X_ben)[0]))
        ben_ridge = float(max(0.0, self.benefit_ridge.predict(X_ben)[0]))
        return {
            "ml_harm_rf": round(pred_rf, 4),
            "ml_harm_xgb": round(pred_xgb, 4),
            "ml_harm_poly": round(pred_poly, 4),
            "ml_harm_ensemble": round((pred_rf + pred_xgb) / 2.0, 4),
            "escalation_probability": round(esc_prob, 4),
            "ml_benefit_rf": round(ben_rf, 2),
            "ml_benefit_ridge": round(ben_ridge, 2),
            "ml_benefit_ensemble": round((ben_rf + ben_ridge) / 2.0, 2),
        }

    def explain_escalation_drivers(
        self,
        knobs: Dict[str, Any],
        harm_category: str,
        harm_dimension: str,
        base_prob: float,
    ) -> Dict[str, Any]:
        """Decomposes LogisticRegression log-odds contributions + tests single-knob interventions."""
        risk_up: List[Dict[str, Any]] = []
        risk_down: List[Dict[str, Any]] = []
        try:
            prep = self.escalation_logit.named_steps.get("preprocessor") or self.escalation_logit[0]
            clf = self.escalation_logit.named_steps.get("classifier") or self.escalation_logit[-1]
            X_row = pd.DataFrame([self._row(knobs, {"Harm_Category": harm_category, "Harm_Dimension": harm_dimension})])
            Xt = prep.transform(X_row)
            arr = Xt.toarray()[0] if hasattr(Xt, "toarray") else np.asarray(Xt)[0]
            coefs = np.asarray(clf.coef_)[0]
            names = list(prep.get_feature_names_out())
            contribs = []
            for fname, val, w in zip(names, arr, coefs):
                impact = float(val * w)
                if abs(impact) > 1e-4:
                    clean_name = fname.replace("num__", "").replace("cat__", "")
                    contribs.append({"feature": clean_name, "log_odds_impact": round(impact, 4)})
            contribs.sort(key=lambda d: d["log_odds_impact"], reverse=True)
            risk_up = [c for c in contribs if c["log_odds_impact"] > 0][:3]
            risk_down = [c for c in reversed(contribs) if c["log_odds_impact"] < 0][:3]
        except Exception:
            pass

        # Single-knob sensitivity: find fastest knob drop in escalation probability
        candidates = [
            ("Human_Oversight_Level", "HUMAN_IN_LOOP", "Upgrade Human Oversight to HUMAN_IN_LOOP"),
            ("Human_Appeal_Mechanism", "FULL", "Enable FULL Human Appeal Mechanism"),
            ("Fallback_Mechanism", "YES", "Add Deterministic Fallback Mechanism"),
            ("Continuous_Monitoring", "YES", "Enable Continuous Monitoring"),
            ("Independent_Audit", "YES", "Mandate Independent Audit"),
        ]
        best_lever = None
        best_drop = 0.0
        for col, target_val, desc in candidates:
            if str(knobs.get(col) or "").upper() == target_val:
                continue
            test_k = dict(knobs)
            test_k[col] = target_val
            X_test = pd.DataFrame([self._row(test_k, {"Harm_Category": harm_category, "Harm_Dimension": harm_dimension})])
            new_p = float(self.escalation_logit.predict_proba(X_test)[0, 1])
            drop = base_prob - new_p
            if drop > best_drop:
                best_drop = drop
                best_lever = {
                    "knob": col,
                    "recommended_value": target_val,
                    "label": desc,
                    "new_probability": round(new_p, 4),
                    "probability_drop_pct": round(drop * 100.0, 2),
                }

        band = "CRITICAL (>= 50%)" if base_prob >= 0.50 else ("ELEVATED (25% - 50%)" if base_prob >= 0.25 else "CONTAINED (< 25%)")
        return {
            "probability": round(base_prob, 4),
            "percentage": round(base_prob * 100.0, 1),
            "crisis_threshold_definition": "P(Severity S_k >= 0.60 | Deployment Architecture)",
            "risk_band": band,
            "top_escalating_drivers": risk_up,
            "top_dampening_drivers": risk_down,
            "fastest_single_knob_fix": best_lever,
        }

    # ------------------------------------------------------------------ mitigation rules
    @staticmethod
    def _apply_rules(levels: Dict[str, int], bk: Dict[str, Any], mk: Dict[str, Any], shift: int = 0):
        lv = dict(levels)
        fired, skipped = [], []
        for knob, dim, ranks, mode in RULES:
            b, m = bk.get(knob), mk.get(knob)
            if b not in ranks or m not in ranks:
                if b != m:
                    skipped.append(f"{knob}: {b} -> {m} not comparable")
                continue
            diff = ranks[m] - ranks[b]
            base_delta = -diff if mode == "step" else -int(diff / 2)
            if base_delta == 0:
                continue
            applied = base_delta + shift
            before = lv[dim]
            lv[dim] = int(np.clip(before + applied, 1, 5))
            fired.append({
                "rule": knob,
                "from": b,
                "to": m,
                "level_dimension": dim,
                "base_delta": base_delta,
                "applied_delta": applied,
                "level_before": before,
                "level_after": lv[dim],
            })
        return lv, fired, skipped

    # ------------------------------------------------------------------ counterfactual
    def simulate_counterfactual(
        self,
        baseline_knobs: Dict[str, Any],
        mitigated_knobs: Dict[str, Any],
        baseline_harms: List[Dict[str, Any]],
        mitigated_harms: Optional[List[Dict[str, Any]]] = None,
        benefit_category: str = "REDUCED_PROCESSING_TIME",
        include_sensitivity: bool = True,
        edge_causes: Optional[List[Dict[str, Any]]] = None,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        warnings: List[str] = []
        uctx = user_context or {}

        # Apply user-specified affected headcount if provided
        bk_in = dict(baseline_knobs or {})
        mk_in = dict(mitigated_knobs or {})
        custom_exp = _num(uctx.get("exposure_count"))
        if custom_exp is not None and custom_exp >= 1:
            bk_in["Exposure_Count"] = int(custom_exp)
            mk_in["Exposure_Count"] = int(custom_exp)

        bk, w = self.normalize_knobs(bk_in, "baseline"); warnings += w
        mk, w = self.normalize_knobs(mk_in, "mitigated"); warnings += w
        base_harms, w = self.normalize_harms(baseline_harms, "baseline_harms"); warnings += w
        if not base_harms:
            raise ValueError("At least one valid harm record is required.")
        mit_in = None
        if mitigated_harms:
            mit_in, w = self.normalize_harms(mitigated_harms, "mitigated_harms"); warnings += w
            mit_in = mit_in or None
        if benefit_category not in VALID_BENEFIT_CATEGORIES:
            warnings.append(f"benefit_category '{benefit_category}' invalid -> REDUCED_PROCESSING_TIME")
            benefit_category = "REDUCED_PROCESSING_TIME"

        # Resolve cohort vulnerability gamma & edge cases
        gamma_base, cohort_labels = self.resolve_cohort_gamma(
            bk.get("Decision_Stakes_Level", "MEDIUM"),
            bk.get("Population_Vulnerability_Level", "MEDIUM"),
            uctx.get("affected_cohorts"),
        )
        clean_edges = self.normalize_edge_causes(edge_causes)
        h_edge_0, edge_trace_0 = self.compute_edge_harm(clean_edges, bk, is_mitigated=False)
        h_edge_1, edge_trace_1 = self.compute_edge_harm(clean_edges, mk, is_mitigated=True)

        primary = base_harms[0]
        ml_base = self.predict_deployment_profile(bk, primary["harm_category"], primary["harm_dimension"], benefit_category)
        ml_mit = self.predict_deployment_profile(mk, primary["harm_category"], primary["harm_dimension"], benefit_category)

        state_harms = mit_in if mit_in else base_harms
        pb, pm = self._harm_ensemble(bk, state_harms), self._harm_ensemble(mk, state_harms)
        lo, hi = ML_SCALE_BAND
        factors = []
        for (rb, xb), (rm, xm) in zip(pb, pm):
            base_ens, mit_ens = (rb + xb) / 2.0, (rm + xm) / 2.0
            raw = mit_ens / max(base_ens, 1e-4)
            fac = float(np.clip(raw, lo, hi))
            factors.append({
                "ml_baseline_pred": round(base_ens, 4),
                "ml_mitigated_pred": round(mit_ens, 4),
                "raw_ratio": round(raw, 4),
                "factor": round(fac, 4),
                "clipped": bool(abs(raw - fac) > 1e-12),
            })

        def build_state(shift: int):
            trace = []
            for h, f in zip(state_harms, factors):
                if mit_in:
                    lv, fired, skipped = dict(h["levels"]), [], []
                else:
                    lv, fired, skipped = self._apply_rules(h["levels"], bk, mk, shift)
                rule_sev = self.compute_power_mean_severity(lv)
                final = round(float(np.clip(rule_sev * f["factor"], 0.0, 1.0)), 6)
                trace.append({
                    "harm_category": h["harm_category"],
                    "harm_dimension": h["harm_dimension"],
                    "confirmation_status": h["confirmation_status"],
                    "confirmation_weight": CONFIRMATION_WEIGHTS[h["confirmation_status"]],
                    "levels_baseline": h["levels"],
                    "levels_mitigated": lv,
                    "baseline_severity": self.compute_power_mean_severity(h["levels"]),
                    "rule_adjusted_severity": rule_sev,
                    "ml_baseline_pred": f["ml_baseline_pred"],
                    "ml_mitigated_pred": f["ml_mitigated_pred"],
                    "ml_scaling_raw_ratio": f["raw_ratio"],
                    "ml_scaling_factor": f["factor"],
                    "ml_scaling_clipped": f["clipped"],
                    "final_severity": final,
                    "rules_fired": fired,
                    "rules_skipped": skipped,
                })
            return trace

        def h_arch_from(trace, key):
            return self.compute_noisy_or_harm([{"confirmation_status": t["confirmation_status"], "severity": t[key]} for t in trace])

        base_trace_state = build_state(0)
        h_arch_0 = self.compute_noisy_or_harm(base_harms)
        h_arch_1 = h_arch_from(base_trace_state, "final_severity")
        h1_rule_only = h_arch_from(base_trace_state, "rule_adjusted_severity")

        # Compound Architectural + Edge-Case Harm via Noisy-OR
        h0 = round(float(1.0 - (1.0 - h_arch_0) * (1.0 - h_edge_0)), 6)
        h1 = round(float(1.0 - (1.0 - h_arch_1) * (1.0 - h_edge_1)), 6)

        u0 = self.compute_utility(ml_base["ml_benefit_ensemble"], benefit_category, h0, gamma_override=gamma_base)
        u1 = self.compute_utility(ml_mit["ml_benefit_ensemble"], benefit_category, h1, gamma_override=gamma_base)

        esc_diag = self.explain_escalation_drivers(bk, primary["harm_category"], primary["harm_dimension"], ml_base["escalation_probability"])

        # Live Math Telemetry Trace (for Math Telemetry Console)
        p0_levels = primary["levels"]
        p0_xs = [round((p0_levels[k] - 1) / 4.0, 2) for k in LEVEL_KEYS]
        math_telemetry = {
            "step_1_axis_normalization": {
                "formula": "x_{k,j} = (L_{k,j} - 1) / 4",
                "primary_harm": primary["harm_category"],
                "raw_levels": p0_levels,
                "normalized_x": dict(zip(LEVEL_KEYS, p0_xs)),
            },
            "step_2_quadratic_power_mean": {
                "formula": "S_k = sqrt((1/5) * sum(x_{k,j}^2))   [q = 2]",
                "substituted": f"sqrt((1/5) * ({' + '.join(f'{x}^2' for x in p0_xs)}))",
                "baseline_primary_severity": primary["severity"],
                "mitigated_primary_rule_severity": base_trace_state[0]["rule_adjusted_severity"],
            },
            "step_3_ml_ratio_scaling": {
                "formula": "S_k^{scaled} = clip(S_k^{rule} * clip(S_ML(mit) / S_ML(base), 0.70, 1.30), 0, 1)",
                "ml_baseline_consensus": base_trace_state[0]["ml_baseline_pred"],
                "ml_mitigated_consensus": base_trace_state[0]["ml_mitigated_pred"],
                "applied_factor": base_trace_state[0]["ml_scaling_factor"],
                "mitigated_primary_final_severity": base_trace_state[0]["final_severity"],
            },
            "step_4_noisy_or_compounding": {
                "formula": "H_total = 1 - (1 - H_arch) * (1 - H_edge),   H = 1 - prod(1 - c_k * S_k)",
                "baseline_h_arch": h_arch_0,
                "baseline_h_edge": h_edge_0,
                "baseline_h_total": h0,
                "mitigated_h_arch": h_arch_1,
                "mitigated_h_edge": h_edge_1,
                "mitigated_h_total": h1,
            },
            "step_5_benefit_p95_normalization": {
                "formula": "B_norm = clip(B_raw / P95(category), 0, 1)",
                "benefit_category": benefit_category,
                "p95_benchmark": u0["p95_normalizer"],
                "baseline_b_raw": u0["benefit_raw"],
                "baseline_b_norm": u0["benefit_norm"],
                "mitigated_b_raw": u1["benefit_raw"],
                "mitigated_b_norm": u1["benefit_norm"],
            },
            "step_6_convex_concave_utility": {
                "formula": "U = B_norm^0.75 - gamma * H_total^1.50",
                "gamma": gamma_base,
                "cohorts_applied": cohort_labels,
                "baseline_substituted": f"{u0['benefit_norm']}^0.75 - {gamma_base} * {h0}^1.50 = {u0['utility']}",
                "mitigated_substituted": f"{u1['benefit_norm']}^0.75 - {gamma_base} * {h1}^1.50 = {u1['utility']}",
            },
        }

        out = {
            "math_version": MATH_VERSION,
            "baseline": {
                "rubric_h_eff": h0,
                "h_arch": h_arch_0,
                "h_edge": h_edge_0,
                "ml": ml_base,
                "utility": u0,
                "clearance": self.classify_clearance(h0, u0["utility"]),
                "harm_trace": [
                    {
                        "harm_category": h["harm_category"],
                        "harm_dimension": h["harm_dimension"],
                        "confirmation_status": h["confirmation_status"],
                        "confirmation_weight": CONFIRMATION_WEIGHTS[h["confirmation_status"]],
                        "levels": h["levels"],
                        "severity": h["severity"],
                    }
                    for h in base_harms
                ],
                "edge_trace": edge_trace_0,
            },
            "mitigated": {
                "rubric_h_eff": h1,
                "h_arch": h_arch_1,
                "h_edge": h_edge_1,
                "h_eff_rule_only": h1_rule_only,
                "ml": ml_mit,
                "utility": u1,
                "clearance": self.classify_clearance(h1, u1["utility"]),
                "harm_trace": base_trace_state,
                "edge_trace": edge_trace_1,
            },
            "delta": {
                "delta_h": round(h1 - h0, 4),
                "delta_b": round(u1["benefit_raw"] - u0["benefit_raw"], 2),
                "delta_u": round(u1["utility"] - u0["utility"], 4),
                "risk_reduction_pct": round(((h0 - h1) / max(h0, 0.0001)) * 100.0, 2),
                "mitigation_efficiency_ratio": round(max(0.0, h0 - h1) / max(0.01, u0["benefit_norm"] - u1["benefit_norm"]), 3),
                "pareto_improved": bool((h1 - h0) < 0 and (u1["utility"] - u0["utility"]) > 0),
            },
            "escalation_analysis": esc_diag,
            "user_context_applied": {
                "exposure_count": bk.get("Exposure_Count"),
                "affected_cohorts": cohort_labels,
                "effective_gamma": gamma_base,
            },
            "math_telemetry": math_telemetry,
            "ml_scaling_band": list(ML_SCALE_BAND),
            "model_caveats": MODEL_CAVEATS,
            "validation_warnings": warnings,
        }

        if include_sensitivity:
            scen = {"base": (h1, u1["utility"])}
            any_fired = any(t["rules_fired"] for t in base_trace_state)
            for name, shift in (("lower_harm_case", -1), ("higher_harm_case", +1)):
                tr = build_state(shift)
                ha = h_arch_from(tr, "final_severity")
                hh = round(float(1.0 - (1.0 - ha) * (1.0 - h_edge_1)), 6)
                uu = self.compute_utility(ml_mit["ml_benefit_ensemble"], benefit_category, hh, gamma_override=gamma_base)
                scen[name] = (hh, uu["utility"])
            hs, us = [v[0] for v in scen.values()], [v[1] for v in scen.values()]
            out["sensitivity_band"] = {
                "definition": "Each fired mitigation rule's level change is shifted by +/-1 level.",
                "rules_fired_any": any_fired,
                "h_eff": {"low": round(min(hs), 4), "base": round(h1, 4), "high": round(max(hs), 4)},
                "utility": {"low": round(min(us), 4), "base": u1["utility"], "high": round(max(us), 4)},
                "clearance": {
                    "best_case": self.classify_clearance(min(hs), max(us))["display"],
                    "base": out["mitigated"]["clearance"]["display"],
                    "worst_case": self.classify_clearance(max(hs), min(us))["display"],
                },
            }
        return out

    # ------------------------------------------------------------------ 3D surface
    def generate_3d_surface(
        self,
        baseline_knobs: Dict[str, Any],
        mitigated_knobs: Dict[str, Any],
        baseline_harms: List[Dict[str, Any]],
        benefit_category: str = "REDUCED_PROCESSING_TIME",
        edge_causes: Optional[List[Dict[str, Any]]] = None,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        x_vals = [10.0, 25.0, 40.0, 55.0, 70.0, 85.0]
        y_labels = ["NONE", "ON_REQUEST", "HUMAN_ON_LOOP", "HUMAN_IN_LOOP"]
        z_utility, z_harm, z_harm_rule_only = [], [], []
        for oversight in y_labels:
            ru, rh, rr = [], [], []
            for ai_pct in x_vals:
                rem = 100.0 - ai_pct
                tk = dict(baseline_knobs)
                tk.update(
                    AI_Only_Work_Percentage=ai_pct,
                    Human_Only_Work_Percentage=round(rem * 0.5, 1),
                    Collaborative_Work_Percentage=round(rem * 0.5, 1),
                    Actual_Replacement_Percentage=round(ai_pct * 0.6, 1),
                    Human_Oversight_Level=oversight,
                )
                if oversight == "HUMAN_IN_LOOP":
                    tk.update(Human_Appeal_Mechanism="FULL", Fallback_Mechanism="YES")
                elif oversight == "HUMAN_ON_LOOP":
                    tk.update(Human_Appeal_Mechanism="LIMITED", Fallback_Mechanism="YES")
                sim = self.simulate_counterfactual(
                    baseline_knobs,
                    tk,
                    baseline_harms,
                    benefit_category=benefit_category,
                    include_sensitivity=False,
                    edge_causes=edge_causes,
                    user_context=user_context,
                )
                ru.append(sim["mitigated"]["utility"]["utility"])
                rh.append(sim["mitigated"]["rubric_h_eff"])
                rr.append(sim["mitigated"]["h_eff_rule_only"])
            z_utility.append(ru); z_harm.append(rh); z_harm_rule_only.append(rr)

        full = self.simulate_counterfactual(
            baseline_knobs,
            mitigated_knobs,
            baseline_harms,
            benefit_category=benefit_category,
            include_sensitivity=False,
            edge_causes=edge_causes,
            user_context=user_context,
        )
        bk, _ = self.normalize_knobs(baseline_knobs, "baseline")
        mk, _ = self.normalize_knobs(mitigated_knobs, "mitigated")
        return {
            "x_label": "AI-Only Work (%)",
            "y_label": "Human Oversight Tier",
            "x_vals": x_vals,
            "y_labels": y_labels,
            "z_utility": z_utility,
            "z_harm": z_harm,
            "z_harm_rule_only": z_harm_rule_only,
            "baseline_marker": {
                "x": bk.get("AI_Only_Work_Percentage", 60.0),
                "y": bk.get("Human_Oversight_Level", "NONE"),
                "z_utility": full["baseline"]["utility"]["utility"],
                "z_harm": full["baseline"]["rubric_h_eff"],
            },
            "mitigated_marker": {
                "x": mk.get("AI_Only_Work_Percentage", 35.0),
                "y": mk.get("Human_Oversight_Level", "HUMAN_IN_LOOP"),
                "z_utility": full["mitigated"]["utility"]["utility"],
                "z_harm": full["mitigated"]["rubric_h_eff"],
            },
        }