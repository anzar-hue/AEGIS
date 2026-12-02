import json
from typing import Any, Dict, List

try:
    from .llm_client import UnifiedLLMClient
    from .math_engine import MathAndMLEngine
except ImportError:
    from llm_client import UnifiedLLMClient
    from math_engine import MathAndMLEngine

VALID_FIELDS = [
    "Recruitment & HR", "Public Administration", "Finance & Insurance",
    "Software & IT", "Healthcare", "Education", "Customer Service",
    "Legal Services", "Transportation & Logistics", "Retail", "Manufacturing",
]

VALID_HARM_CATEGORIES = [
    "DISCRIMINATION", "DENIAL_OF_APPEAL", "EMPLOYMENT_TERMINATION",
    "DATA_EXPOSURE", "LOSS_OF_HUMAN_CONTROL", "JOB_DISPLACEMENT",
    "WORKLOAD_OR_ROLE_CHANGE", "UNAUTHORIZED_DATA_COLLECTION",
    "AUTONOMY_RESTRICTION", "LACK_OF_TRANSPARENCY", "OPPORTUNITY_REDUCTION",
    "MANIPULATION", "LACK_OF_ACCOUNTABILITY", "UNJUSTIFIED_AUTOMATED_DECISION",
]

VALID_BENEFIT_CATEGORIES = [
    "REDUCED_PROCESSING_TIME", "COST_REDUCTION", "PRODUCTIVITY",
    "ACCESSIBILITY", "ACCURACY", "NEW_WORK_OPPORTUNITIES",
]


class FourAgentOrchestrator:
    def __init__(self):
        self.llm = UnifiedLLMClient()
        self.engine = MathAndMLEngine()

    # =========================================================================
    # AGENT 1: SENTINEL (Predicate & Parameter Extractor)
    # =========================================================================
    def run_sentinel_extractor(self, scenario_text: str) -> Dict[str, Any]:
        system_prompt = f"""
You are SENTINEL (Agent 1 — Predicate & Parameter Extractor) in AEGIS-HIA (AgenticX 2.0).
Read the AI deployment/incident scenario and extract verifiable structured parameters. Do NOT compute final scores.

Return strict JSON:
{{
  "scenario_title": "Short 5-8 word title",
  "context_summary": "1-2 sentence summary of who is affected",
  "benefit_category": "One of {VALID_BENEFIT_CATEGORIES}",
  "deployment_knobs": {{
    "Field": "One of {VALID_FIELDS}",
    "AI_Capability_Level": "BASIC_RULE_ASSISTED | ML_ASSISTED | AUTONOMOUS_AGENT",
    "AI_Only_Work_Percentage": 0-100,
    "Human_Only_Work_Percentage": 0-100,
    "Collaborative_Work_Percentage": 0-100,
    "Actual_Replacement_Percentage": 0-100,
    "AI_Accuracy": 0.50-0.99,
    "Exposure_Count": integer,
    "Human_Oversight_Level": "NONE | ON_REQUEST | HUMAN_ON_LOOP | HUMAN_IN_LOOP",
    "Independent_Audit": "YES | NO",
    "Privacy_Safeguards": "NONE | BASIC | STRONG",
    "Security_Controls": "NONE | BASIC | STRONG",
    "Transparency_Mechanism": "NONE | NOTICE_ONLY | FULL",
    "Human_Appeal_Mechanism": "NONE | LIMITED | FULL",
    "Continuous_Monitoring": "YES | NO",
    "Fallback_Mechanism": "YES | NO",
    "Data_Sensitivity_Class": "LOW | MEDIUM | HIGH",
    "Decision_Stakes_Level": "LOW | MEDIUM | HIGH",
    "Population_Vulnerability_Level": "LOW | MEDIUM | HIGH"
  }},
  "harms": [
    {{
      "harm_category": "One of {VALID_HARM_CATEGORIES}",
      "harm_dimension": "SOVEREIGNTY | EMPLOYMENT",
      "confirmation_status": "CONFIRMED | ALLEGED | SUSPECTED | UNKNOWN",
      "predicates": [
        {{"predicate_name": "e.g. HumanReviewAbsent", "assertion_status": "CONFIRMED | SUSPECTED"}}
      ],
      "levels": {{"Nature": 1-5, "Magnitude": 1-5, "Scope": 1-5, "Duration": 1-5, "Reversibility": 1-5}},
      "rationale": "Brief justification for L1..L5"
    }}
  ],
  "math_note": "1 sentence explaining how these 1-5 levels normalize to [0,1] for the q=2 Power Mean."
}}
Constraint: AI_Only + Human_Only + Collaborative MUST equal 100.
"""
        extracted = self.llm.call_json(system_prompt, f"Scenario:\n{scenario_text}", temperature=0.0)

        knobs = extracted["deployment_knobs"]
        p_a = float(knobs.get("AI_Only_Work_Percentage", 60))
        p_h = float(knobs.get("Human_Only_Work_Percentage", 20))
        p_c = float(knobs.get("Collaborative_Work_Percentage", 20))
        total = p_a + p_h + p_c or 100.0
        knobs["AI_Only_Work_Percentage"] = round(p_a * 100.0 / total, 1)
        knobs["Human_Only_Work_Percentage"] = round(p_h * 100.0 / total, 1)
        knobs["Collaborative_Work_Percentage"] = round(
            100.0 - knobs["AI_Only_Work_Percentage"] - knobs["Human_Only_Work_Percentage"], 1
        )
        knobs["Actual_Replacement_Percentage"] = min(
            float(knobs.get("Actual_Replacement_Percentage", p_a * 0.6)),
            knobs["AI_Only_Work_Percentage"],
        )
        return extracted

    # =========================================================================
    # AGENT 2: AEGIS-AUDITOR (Clinical Auditor & Mitigation Architect)
    # =========================================================================
    def run_auditor_mitigator(
        self,
        scenario_text: str,
        extracted: Dict[str, Any],
        baseline_math: Dict[str, Any],
    ) -> Dict[str, Any]:
        system_prompt = """
You are AEGIS-AUDITOR (Agent 2 — Clinical Auditor & Mitigation Architect) in AEGIS-HIA (AgenticX 2.0).
You receive the scenario, SENTINEL's extracted parameters, and the deterministic Python Math/ML baseline.

DUTY A — MISMATCH AUDIT:
Check if SENTINEL's rubric levels contradict the real-world severity (e.g., permanent harm given Reversibility=1, or no appeal given Reversibility=2).
If a genuine mismatch exists, set "mismatch_flagged": true and provide "proposed_override_harms" + "mismatch_reason".

DUTY B — CONCRETE ENGINEERING MITIGATIONS (Never say "stop using AI"):
Design 3 to 4 realistic, production-grade interventions (confidence-threshold routing, deterministic fallback, audit logs, human appeal portal) and map them into "mitigated_knobs".

Return strict JSON:
{
  "mismatch_flagged": true | false,
  "mismatch_reason": "Clear explanation if true, else 'No semantic mismatch detected.'",
  "proposed_override_harms": null | [ ...same schema as SENTINEL harms... ],
  "mitigations": [
    {
      "stage": "Stage 1: ...",
      "action": "Concrete engineering action",
      "parameter_targeted": "e.g. Human_Oversight_Level, Fallback_Mechanism",
      "expected_tradeoff": "Realistic cost/latency impact"
    }
  ],
  "mitigated_knobs": { ...exact full copy of deployment_knobs with upgraded safeguards... }
}
Constraint: AI_Only + Human_Only + Collaborative MUST equal 100, and Actual_Replacement <= AI_Only.
"""
        user_prompt = json.dumps(
            {
                "scenario_text": scenario_text,
                "sentinel_extraction": extracted,
                "baseline_math_output": baseline_math,
            },
            indent=2,
        )
        return self.llm.call_json(system_prompt, user_prompt, temperature=0.0)

    # =========================================================================
    # AGENT 3: ARBITER (Conditional Verifier & HITL Appeal Gate)
    # =========================================================================
    def run_arbiter_appeal(
        self,
        scenario_text: str,
        extracted: Dict[str, Any],
        baseline_math: Dict[str, Any],
        auditor_output: Dict[str, Any],
    ) -> Dict[str, Any]:
        proposed_harms = auditor_output.get("proposed_override_harms") or extracted["harms"]
        for h in proposed_harms:
            h["severity"] = self.engine.compute_power_mean_severity(h["levels"])
        proposed_h_eff = self.engine.compute_noisy_or_harm(proposed_harms)

        system_prompt = """
You are ARBITER (Agent 3 — Independent Verifier & HITL Appeal Officer) in AEGIS-HIA (AgenticX 2.0).
AEGIS-AUDITOR flagged a potential mismatch in SENTINEL's extraction. Audit the full chain and submit a concise, neutral APPEAL to the Human Statistician.
NEVER silently overwrite numbers—present Original vs. Proposed H_eff and recommend APPROVE_OVERRIDE or REJECT_OVERRIDE.

Return strict JSON:
{
  "appeal_required": true,
  "recommendation": "APPROVE_OVERRIDE | REJECT_OVERRIDE",
  "audit_findings": "2-3 sentences verifying whether the override is mathematically and contextually valid.",
  "original_h_eff": float,
  "proposed_h_eff": float,
  "human_decision_prompt": "One clear question asking the Human Statistician to approve or reject."
}
"""
        user_prompt = json.dumps(
            {
                "scenario_text": scenario_text,
                "sentinel_harms": extracted["harms"],
                "original_h_eff": baseline_math["rubric_h_eff"],
                "auditor_mismatch_reason": auditor_output["mismatch_reason"],
                "proposed_harms": proposed_harms,
                "proposed_h_eff": proposed_h_eff,
            },
            indent=2,
        )
        appeal = self.llm.call_json(system_prompt, user_prompt, temperature=0.0)
        appeal["original_h_eff"] = baseline_math["rubric_h_eff"]
        appeal["proposed_h_eff"] = proposed_h_eff
        appeal["proposed_override_harms"] = proposed_harms
        return appeal

    # =========================================================================
    # AGENT 4: CHRONICLE (Statistician & Math Explainer)
    # =========================================================================
    def run_chronicle_explainer(
        self,
        scenario_title: str,
        context_summary: str,
        simulation_result: Dict[str, Any],
        mitigations: List[Dict[str, Any]],
        appeal_status: str = "NO_APPEAL_NEEDED",
    ) -> Dict[str, Any]:
        system_prompt = """
You are CHRONICLE (Agent 4 — Statistician & Math Communicator) in AEGIS-HIA (AgenticX 2.0).
You do ZERO math and NEVER modify numbers. Explain the verified Before vs. After telemetry clearly for researchers and hackathon judges.

Return strict JSON:
{
  "executive_verdict": "1-2 punchy sentences summarizing the counterfactual result.",
  "why_harm_changed": "Explain which governance knobs drove ΔH (Power Mean q=2 + Noisy-OR) and Escalation Probability.",
  "benefit_tradeoff_analysis": "Explain ΔB and why Utility U = B^0.75 - γ·H^1.5 moved (concave benefit vs. convex harm penalty).",
  "impact_takeaway": "1-2 sentences on real-world societal impact."
}
"""
        user_prompt = json.dumps(
            {
                "scenario_title": scenario_title,
                "context_summary": context_summary,
                "appeal_status": appeal_status,
                "mitigations": mitigations,
                "verified_telemetry": simulation_result,
            },
            indent=2,
        )
        return self.llm.call_json(system_prompt, user_prompt, temperature=0.2)

    def run_chronicle_chat(self, user_message: str, context_stats: Dict[str, Any]) -> Dict[str, Any]:
        system_prompt = (
            "You are CHRONICLE, the AI Policy & Math Advisor in AEGIS-HIA (AgenticX 2.0). "
            "Answer concisely using ONLY the provided deterministic telemetry. Never invent statistics."
        )
        user_prompt = f"LIVE TELEMETRY:\n{json.dumps(context_stats, indent=2)}\n\nQUESTION:\n{user_message}"
        reply = self.llm.call_text(system_prompt, user_prompt, temperature=0.2, json_mode=False)
        return {"reply": reply, "mode": f"GROQ ({self.llm.active_model})"}

    # =========================================================================
    # FULL 4-AGENT PIPELINE RUNNER
    # =========================================================================
    def run_full_analysis(self, scenario_text: str) -> Dict[str, Any]:
        extracted = self.run_sentinel_extractor(scenario_text)
        base_knobs = extracted["deployment_knobs"]
        base_harms = extracted["harms"]
        ben_cat = extracted.get("benefit_category", "REDUCED_PROCESSING_TIME")

        baseline_sim = self.engine.simulate_counterfactual(
            baseline_knobs=base_knobs,
            mitigated_knobs=base_knobs,
            baseline_harms=base_harms,
            benefit_category=ben_cat,
        )["baseline"]

        auditor = self.run_auditor_mitigator(scenario_text, extracted, baseline_sim)
        mit_knobs = auditor["mitigated_knobs"]

        appeal = None
        if auditor.get("mismatch_flagged"):
            appeal = self.run_arbiter_appeal(scenario_text, extracted, baseline_sim, auditor)

        sim_result = self.engine.simulate_counterfactual(
            baseline_knobs=base_knobs,
            mitigated_knobs=mit_knobs,
            baseline_harms=base_harms,
            benefit_category=ben_cat,
        )

        appeal_status = "PENDING_HUMAN_APPROVAL" if appeal else "NO_APPEAL_NEEDED"
        explanation = self.run_chronicle_explainer(
            scenario_title=extracted.get("scenario_title", "AI Deployment Audit"),
            context_summary=extracted.get("context_summary", ""),
            simulation_result=sim_result,
            mitigations=auditor.get("mitigations", []),
            appeal_status=appeal_status,
        )

        return {
            "agent_1_extraction": extracted,
            "agent_2_audit_mitigation": auditor,
            "agent_3_appeal": appeal,
            "simulation": sim_result,
            "agent_4_explanation": explanation,
        }