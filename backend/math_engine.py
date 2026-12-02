import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BACKEND_DIR / "models"

CONFIRMATION_WEIGHTS = {
    "CONFIRMED": 1.0,
    "ALLEGED": 0.25,
    "SUSPECTED": 0.20,
    "UNKNOWN": 0.10,
    "CONTRADICTED": 0.0,
}

STAKES_VULN_GAMMA = {
    ("LOW", "LOW"): 1.00,
    ("LOW", "MEDIUM"): 1.05,
    ("LOW", "HIGH"): 1.15,
    ("MEDIUM", "LOW"): 1.10,
    ("MEDIUM", "MEDIUM"): 1.25,
    ("MEDIUM", "HIGH"): 1.35,
    ("HIGH", "LOW"): 1.25,
    ("HIGH", "MEDIUM"): 1.40,
    ("HIGH", "HIGH"): 1.50,
}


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

    # ---------------------------------------------------------
    # 1. DETERMINISTIC RUBRIC MATH (Power Mean q=2 + Noisy-OR)
    # ---------------------------------------------------------
    @staticmethod
    def compute_power_mean_severity(levels: Dict[str, int]) -> float:
        """
        Normalizes L_i in {1..5} -> x_i = (L_i - 1) / 4 in [0, 1],
        then computes quadratic power mean (q=2) to amplify severe spikes.
        """
        keys = ["Nature", "Magnitude", "Scope", "Duration", "Reversibility"]
        xs = []
        for k in keys:
            val = max(1, min(5, int(levels.get(k, 3))))
            xs.append((val - 1.0) / 4.0)
        return round(float(np.sqrt(np.mean(np.square(xs)))), 6)

    @staticmethod
    def compute_noisy_or_harm(harms: List[Dict[str, Any]]) -> float:
        """
        Evidence-weighted Noisy-OR compound harm:
        H_eff = 1 - prod(1 - c_k * S_k), strictly bounded in [0, 1].
        """
        survival = 1.0
        for h in harms:
            status = str(h.get("confirmation_status", "CONFIRMED")).upper()
            c_k = CONFIRMATION_WEIGHTS.get(status, 0.25)
            s_k = float(h.get("severity", 0.0))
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
    ) -> Dict[str, float]:
        """
        Concave-Benefit / Convex-Harm Governance Utility:
        U = B_norm^alpha - gamma(Stakes, Vuln) * H_eff^beta
        """
        p95 = float(self.benefit_p95.get(benefit_category, 50.0))
        b_norm = float(np.clip(benefit_raw / max(p95, 1.0), 0.0, 1.0))
        gamma = STAKES_VULN_GAMMA.get(
            (str(stakes).upper(), str(vulnerability).upper()), 1.25
        )
        utility = (b_norm ** alpha) - gamma * (h_eff ** beta)
        return {
            "benefit_raw": round(float(benefit_raw), 2),
            "benefit_norm": round(b_norm, 4),
            "gamma": gamma,
            "h_eff": round(float(h_eff), 4),
            "utility": round(float(utility), 4),
        }

    # ---------------------------------------------------------
    # 2. MULTI-ML INFERENCE (RF, XGBoost, Poly+Ridge, Logit)
    # ---------------------------------------------------------
    def predict_deployment_profile(
        self,
        deployment_knobs: Dict[str, Any],
        harm_category: str = "DISCRIMINATION",
        harm_dimension: str = "SOVEREIGNTY",
        benefit_category: str = "REDUCED_PROCESSING_TIME",
    ) -> Dict[str, Any]:
        harm_row = dict(deployment_knobs)
        harm_row["Harm_Category"] = harm_category
        harm_row["Harm_Dimension"] = harm_dimension
        X_harm = pd.DataFrame([harm_row])

        ben_row = dict(deployment_knobs)
        ben_row["Benefit_Category"] = benefit_category
        X_ben = pd.DataFrame([ben_row])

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

    # ---------------------------------------------------------
    # 3. FULL COUNTERFACTUAL COMPARISON (Before vs. After)
    # ---------------------------------------------------------
    def simulate_counterfactual(
        self,
        baseline_knobs: Dict[str, Any],
        mitigated_knobs: Dict[str, Any],
        baseline_harms: List[Dict[str, Any]],
        mitigated_harms: Optional[List[Dict[str, Any]]] = None,
        benefit_category: str = "REDUCED_PROCESSING_TIME",
    ) -> Dict[str, Any]:
        primary_cat = baseline_harms[0].get("harm_category", "DISCRIMINATION")
        primary_dim = baseline_harms[0].get("harm_dimension", "SOVEREIGNTY")

        for h in baseline_harms:
            if "severity" not in h:
                h["severity"] = self.compute_power_mean_severity(h["levels"])
        h0_rubric = self.compute_noisy_or_harm(baseline_harms)

        ml_base = self.predict_deployment_profile(
            baseline_knobs, primary_cat, primary_dim, benefit_category
        )
        ml_mit = self.predict_deployment_profile(
            mitigated_knobs, primary_cat, primary_dim, benefit_category
        )

        if mitigated_harms:
            for h in mitigated_harms:
                if "severity" not in h:
                    h["severity"] = self.compute_power_mean_severity(h["levels"])
            h1_rubric = self.compute_noisy_or_harm(mitigated_harms)
        else:
            adjusted_harms = []
            for h in baseline_harms:
                lvl = dict(h["levels"])
                if baseline_knobs.get("Human_Appeal_Mechanism") == "NONE" and mitigated_knobs.get("Human_Appeal_Mechanism") in ("LIMITED", "FULL"):
                    lvl["Reversibility"] = max(1, lvl["Reversibility"] - (2 if mitigated_knobs["Human_Appeal_Mechanism"] == "FULL" else 1))
                if baseline_knobs.get("Fallback_Mechanism") == "NO" and mitigated_knobs.get("Fallback_Mechanism") == "YES":
                    lvl["Duration"] = max(1, lvl["Duration"] - 1)
                if baseline_knobs.get("Human_Oversight_Level") == "NONE" and mitigated_knobs.get("Human_Oversight_Level") in ("HUMAN_IN_LOOP", "HUMAN_ON_LOOP"):
                    lvl["Magnitude"] = max(1, lvl["Magnitude"] - 1)
                if baseline_knobs.get("Continuous_Monitoring") == "NO" and mitigated_knobs.get("Continuous_Monitoring") == "YES":
                    lvl["Scope"] = max(1, lvl["Scope"] - 1)

                new_h = dict(h)
                new_h["levels"] = lvl
                new_h["severity"] = self.compute_power_mean_severity(lvl)
                adjusted_harms.append(new_h)
            h1_rubric = self.compute_noisy_or_harm(adjusted_harms)

        u0 = self.compute_utility(
            benefit_raw=ml_base["ml_benefit_ensemble"],
            benefit_category=benefit_category,
            h_eff=h0_rubric,
            stakes=baseline_knobs.get("Decision_Stakes_Level", "MEDIUM"),
            vulnerability=baseline_knobs.get("Population_Vulnerability_Level", "MEDIUM"),
        )
        u1 = self.compute_utility(
            benefit_raw=ml_mit["ml_benefit_ensemble"],
            benefit_category=benefit_category,
            h_eff=h1_rubric,
            stakes=mitigated_knobs.get("Decision_Stakes_Level", "MEDIUM"),
            vulnerability=mitigated_knobs.get("Population_Vulnerability_Level", "MEDIUM"),
        )

        delta_h = round(h1_rubric - h0_rubric, 4)
        delta_b = round(u1["benefit_raw"] - u0["benefit_raw"], 2)
        delta_u = round(u1["utility"] - u0["utility"], 4)
        risk_reduction_pct = round(
            ((h0_rubric - h1_rubric) / max(h0_rubric, 0.0001)) * 100.0, 2
        )
        b_loss = max(0.01, u0["benefit_norm"] - u1["benefit_norm"])
        efficiency_ratio = round(max(0.0, h0_rubric - h1_rubric) / b_loss, 3)

        return {
            "baseline": {"rubric_h_eff": h0_rubric, "ml": ml_base, "utility": u0},
            "mitigated": {"rubric_h_eff": h1_rubric, "ml": ml_mit, "utility": u1},
            "delta": {
                "delta_h": delta_h,
                "delta_b": delta_b,
                "delta_u": delta_u,
                "risk_reduction_pct": risk_reduction_pct,
                "mitigation_efficiency_ratio": efficiency_ratio,
                "pareto_improved": (delta_h < 0 and delta_u > 0),
            },
        }

    # ---------------------------------------------------------
    # 4. SCENARIO-SPECIFIC 3D MESH SURFACE GENERATOR
    # ---------------------------------------------------------
    def generate_3d_surface(
        self,
        baseline_knobs: Dict[str, Any],
        mitigated_knobs: Dict[str, Any],
        baseline_harms: List[Dict[str, Any]],
        benefit_category: str = "REDUCED_PROCESSING_TIME",
    ) -> Dict[str, Any]:
        x_vals = [10.0, 25.0, 40.0, 55.0, 70.0, 85.0]
        y_labels = ["NONE", "ON_REQUEST", "HUMAN_ON_LOOP", "HUMAN_IN_LOOP"]
        z_utility = []
        z_harm = []

        for oversight in y_labels:
            row_u = []
            row_h = []
            for ai_pct in x_vals:
                rem = 100.0 - ai_pct
                test_knobs = dict(baseline_knobs)
                test_knobs["AI_Only_Work_Percentage"] = ai_pct
                test_knobs["Human_Only_Work_Percentage"] = round(rem * 0.5, 1)
                test_knobs["Collaborative_Work_Percentage"] = round(rem * 0.5, 1)
                test_knobs["Actual_Replacement_Percentage"] = round(ai_pct * 0.6, 1)
                test_knobs["Human_Oversight_Level"] = oversight
                if oversight == "HUMAN_IN_LOOP":
                    test_knobs["Human_Appeal_Mechanism"] = "FULL"
                    test_knobs["Fallback_Mechanism"] = "YES"
                elif oversight == "HUMAN_ON_LOOP":
                    test_knobs["Human_Appeal_Mechanism"] = "LIMITED"
                    test_knobs["Fallback_Mechanism"] = "YES"

                sim = self.simulate_counterfactual(
                    baseline_knobs=baseline_knobs,
                    mitigated_knobs=test_knobs,
                    baseline_harms=baseline_harms,
                    benefit_category=benefit_category,
                )
                row_u.append(sim["mitigated"]["utility"]["utility"])
                row_h.append(sim["mitigated"]["rubric_h_eff"])
            z_utility.append(row_u)
            z_harm.append(row_h)

        full_sim = self.simulate_counterfactual(
            baseline_knobs, mitigated_knobs, baseline_harms, benefit_category=benefit_category
        )
        return {
            "x_label": "AI-Only Work (%)",
            "y_label": "Human Oversight Tier",
            "x_vals": x_vals,
            "y_labels": y_labels,
            "z_utility": z_utility,
            "z_harm": z_harm,
            "baseline_marker": {
                "x": baseline_knobs.get("AI_Only_Work_Percentage", 60.0),
                "y": baseline_knobs.get("Human_Oversight_Level", "NONE"),
                "z_utility": full_sim["baseline"]["utility"]["utility"],
                "z_harm": full_sim["baseline"]["rubric_h_eff"],
            },
            "mitigated_marker": {
                "x": mitigated_knobs.get("AI_Only_Work_Percentage", 35.0),
                "y": mitigated_knobs.get("Human_Oversight_Level", "HUMAN_IN_LOOP"),
                "z_utility": full_sim["mitigated"]["utility"]["utility"],
                "z_harm": full_sim["mitigated"]["rubric_h_eff"],
            },
        }