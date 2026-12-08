"""
AEGIS-HIA 4-Agent Adversarial Council & Orchestrator (v2.3 — Groq Primary + Gemini + Offline Fallback).
"""
import json
import logging
from typing import Any, Dict, List, Optional

try:
    from .fallback_engine import (
        heuristic_auditor_mitigations,
        heuristic_extract_scenario,
        synthesize_chronicle_brief,
        synthesize_chronicle_chat,
    )
    from .llm_client import UnifiedLLMClient
    from .math_engine import (
        KNOB_VOCAB,
        TAXONOMY,
        VALID_BENEFIT_CATEGORIES,
        MathAndMLEngine,
    )
except ImportError:
    from fallback_engine import (
        heuristic_auditor_mitigations,
        heuristic_extract_scenario,
        synthesize_chronicle_brief,
        synthesize_chronicle_chat,
    )
    from llm_client import UnifiedLLMClient
    from math_engine import (
        KNOB_VOCAB,
        TAXONOMY,
        VALID_BENEFIT_CATEGORIES,
        MathAndMLEngine,
    )

log = logging.getLogger("aegis.agents")

GLOBAL_HARNESS_BLOCK = """
OFFICIAL GLOBAL AI GOVERNANCE HARNESSES (map recommendations directly to applicable clauses):
1. EU AI Act (Reg. 2024/1689): Annex III High-Risk obligations (Art. 9 Risk Management, Art. 13 Transparency, Art. 14 Human Oversight, Art. 15 Robustness) & Art. 50 AI Disclosure.
2. NIST AI RMF 1.0 & Generative AI Profile (AI 600-1): Govern, Map, Measure, Manage functions; Confabulation/Hallucination, Data Privacy, and Information Security controls.
3. ISO/IEC 42001: Certifiable AI Management System (AIMS) impact assessments, continuous monitoring (Annex A.9), and documented human intervention logs.
4. OWASP Top 10 for Agentic Applications (2026): ASI01 Agent Goal Hijack/Prompt Injection, ASI02 Tool Misuse, ASI06 Memory/Context Poisoning, ASI08 Cascading Failures, ASI09 Human-Agent Trust Exploitation.
5. India AI Governance Guidelines (MeitY) & DPDP Act 2023: Seven Sutras (Fairness, Accountability, Understandable by Design, Safety), graded liability, HITL gates for autonomous agents, and accessible citizen grievance redressal.
""".strip()

SENTINEL_SYSTEM_PROMPT = f"""
You are AGENT 1: SENTINEL in AEGIS-HIA (Zero-LLM-Math Governance Harness).
Extract structured socio-technical deployment parameters and harm/benefit predicates from the scenario text.
STRICT RULE: Do NOT compute overall risk scores or utility. Only assign discrete 1-5 rubric levels.

Allowed Harm Categories (choose ONLY from this exact list):
{json.dumps(sorted(TAXONOMY.keys()))}

Allowed Benefit Categories (choose ONE):
{json.dumps(VALID_BENEFIT_CATEGORIES)}

Allowed Deployment Knob Values:
{json.dumps(KNOB_VOCAB)}

Rubric Level Definitions (integer 1 to 5 for each axis):
- Nature: 1=minor inconvenience, 3=material financial/access barrier, 5=severe rights/livelihood/safety violation
- Magnitude: 1=negligible impact per person, 3=significant setback, 5=catastrophic life-altering impact
- Scope: 1=isolated individuals, 3=hundreds/local cohort, 5=mass population / systemic scale (>10,000)
- Duration: 1=minutes/hours, 3=weeks/months, 5=permanent / multi-year
- Reversibility: 1=instantly reversible, 3=reversible only with effort, 5=irreversible / no recourse

Return ONLY strict JSON:
{{
  "scenario_title": "Short crisp title (max 8 words)",
  "context_summary": "1-2 sentence neutral factual summary of the deployment.",
  "benefit_category": "ONE_VALID_BENEFIT_CATEGORY",
  "knobs": {{
    "Field": "Sector name (e.g. Recruitment & HR, Finance & Insurance, Public Administration, Education, Healthcare, Software & IT)",
    "AI_Capability_Level": "...",
    "AI_Only_Work_Percentage": 75,
    "Human_Only_Work_Percentage": 10,
    "Collaborative_Work_Percentage": 15,
    "Actual_Replacement_Percentage": 50,
    "AI_Accuracy": 0.84,
    "Exposure_Count": 1000,
    "Human_Oversight_Level": "...",
    "Independent_Audit": "...",
    "Privacy_Safeguards": "...",
    "Security_Controls": "...",
    "Transparency_Mechanism": "...",
    "Human_Appeal_Mechanism": "...",
    "Continuous_Monitoring": "...",
    "Fallback_Mechanism": "...",
    "Data_Sensitivity_Class": "...",
    "Decision_Stakes_Level": "...",
    "Population_Vulnerability_Level": "..."
  }},
  "harms": [
    {{
      "harm_category": "EXACT_CATEGORY_FROM_LIST",
      "confirmation_status": "CONFIRMED | ALLEGED | SUSPECTED",
      "evidence_note": "1-sentence grounded reason from scenario",
      "levels": {{"Nature": 4, "Magnitude": 4, "Scope": 4, "Duration": 3, "Reversibility": 4}}
    }}
  ]
}}
"""

AUDITOR_SYSTEM_PROMPT = f"""
You are AGENT 2: AEGIS-AUDITOR (Adversarial Governance & Mitigation Architect).
Review SENTINEL's extraction against the raw scenario text and any user-selected operational/adversarial edge cases.
1. Check if SENTINEL under-estimated any harm level or missed an obvious harm implied by the text. If yes, set "audit_passed": false and provide "proposed_override_harms".
2. Design realistic, high-leverage engineering & governance safeguards ("mitigated_knobs") that reduce harm while preserving reasonable operational efficiency. Do NOT alter context fields (Field, Exposure_Count, Data_Sensitivity_Class, Decision_Stakes_Level, Population_Vulnerability_Level).
3. Ground each mitigation in the official global governance harnesses below.

{GLOBAL_HARNESS_BLOCK}

Allowed Knob Values:
{json.dumps(KNOB_VOCAB)}

Return ONLY strict JSON:
{{
  "audit_passed": true,
  "mismatch_reason": "Empty if audit_passed is true, else 1-2 sentences explaining what Sentinel missed or under-rated.",
  "proposed_override_harms": [],
  "mitigated_knobs": {{
    "AI_Only_Work_Percentage": 35,
    "Human_Only_Work_Percentage": 20,
    "Collaborative_Work_Percentage": 45,
    "Actual_Replacement_Percentage": 20,
    "Human_Oversight_Level": "HUMAN_IN_LOOP",
    "Independent_Audit": "YES",
    "Privacy_Safeguards": "STRONG",
    "Security_Controls": "STRONG",
    "Transparency_Mechanism": "EXPLANATION_AVAILABLE",
    "Human_Appeal_Mechanism": "FULL",
    "Continuous_Monitoring": "YES",
    "Fallback_Mechanism": "YES"
  }},
  "mitigations": [
    {{
      "control": "Name of engineering/governance control",
      "knob_changed": "Exact knob key",
      "target_value": "New knob value",
      "harness_reference": "Exact clause (e.g. EU AI Act Art. 14 / OWASP ASI01 / India MeitY)",
      "rationale": "1-sentence explanation of how this reduces harm"
    }}
  ]
}}
"""

CHRONICLE_SYSTEM_PROMPT = f"""
You are AGENT 4: CHRONICLE (Lead AI Governance Statistician & Policy Communicator) in AEGIS-HIA.
Translate the deterministic math and ML simulation payload into a crystal-clear, executive governance brief.
STRICT RULE: Never invent or alter numbers. Quote ONLY the exact numbers provided in the simulation JSON.

{GLOBAL_HARNESS_BLOCK}

Return ONLY strict JSON with BOTH summary and deep-dive sections:
{{
  "headline": "Crisp 1-line governance verdict headline",
  "verdict_summary": "2-sentence synthesis of baseline risk, clearance tier, and post-mitigation shift.",
  "harm_analysis": "Explain specifically WHICH harms occurred and WHY (distinguishing deployment architecture flaws from operational/adversarial edge-case causes).",
  "benefit_analysis": "Explain multi-dimensional benefits beyond raw speed (operational efficiency, solution consistency, error reduction, accessibility, throughput, and cost savings).",
  "future_probable_harms": [
    {{
      "risk_title": "Specific downstream harm likely to emerge next in this sector/workflow",
      "mechanism": "How this failure develops over time in this exact domain/company type",
      "early_warning_signal": "Concrete metric or telemetry signal to monitor"
    }}
  ],
  "escalation_interpretation": "Plain-English statistical explanation of the Escalation Probability, its top log-odds drivers, and the single fastest knob fix.",
  "tradeoff_analysis": "Explain the counterfactual delta (Delta H, Delta B, Delta U, sensitivity bounds) and whether mitigations achieve Pareto improvement.",
  "recommended_actions": [
    "Action 1 mapped to an official global harness clause",
    "Action 2 mapped to an official global harness clause",
    "Action 3 mapped to an official global harness clause"
  ]
}}
"""


class FourAgentOrchestrator:
    def __init__(self, models_dir=None):
        self.llm = UnifiedLLMClient()
        self.engine = MathAndMLEngine(models_dir) if models_dir else MathAndMLEngine()

    def polish_input_text(self, raw_text: str, context_hint: str = "scenario") -> Dict[str, Any]:
        sys_prompt = (
            "You are CHRONICLE Pre-Flight Editor in AEGIS-HIA. Rewrite the user's draft into clear, "
            "grammatically clean, unambiguous English while preserving every technical detail, number, "
            "stakeholder group, and failure mode. Do NOT invent new facts.\n"
            'Return ONLY JSON: {"polished_text": "...", "changes_made": ["short note"]}'
        )
        try:
            res = self.llm.call_json(
                sys_prompt,
                f"Context type: {context_hint}\nDraft text:\n{raw_text}",
                temperature=0.0,
                task="narrative",
            )
            polished = str(res.get("polished_text") or raw_text).strip()
            return {
                "original_text": raw_text,
                "polished_text": polished or raw_text,
                "changes_made": res.get("changes_made") or [],
            }
        except Exception as e:
            log.warning("Polish LLM unavailable (%s); returning normalized original text.", e)
            cleaned = " ".join(raw_text.split())
            return {
                "original_text": raw_text,
                "polished_text": cleaned,
                "changes_made": ["Whitespace normalized (offline fallback)"],
            }

    def run_chronicle_explainer(
        self,
        scenario_title: str,
        context_summary: str,
        simulation_result: Dict[str, Any],
        mitigations: List[Dict[str, Any]],
        appeal_status: str = "AUTO_VERIFIED",
    ) -> Dict[str, Any]:
        payload = {
            "scenario_title": scenario_title,
            "context_summary": context_summary,
            "appeal_status": appeal_status,
            "baseline": simulation_result.get("baseline"),
            "mitigated": simulation_result.get("mitigated"),
            "delta": simulation_result.get("delta"),
            "sensitivity_band": simulation_result.get("sensitivity_band"),
            "escalation_analysis": simulation_result.get("escalation_analysis"),
            "user_context_applied": simulation_result.get("user_context_applied"),
            "mitigations": mitigations,
        }
        try:
            return self.llm.call_json(
                CHRONICLE_SYSTEM_PROMPT,
                f"Generate governance brief for:\n{json.dumps(payload, default=str)}",
                temperature=0.15,
                task="narrative",
            )
        except Exception as e:
            log.warning("Chronicle LLM failed (%s); using deterministic Chronicle synthesizer.", e)
            return synthesize_chronicle_brief(
                scenario_title=scenario_title,
                context_summary=context_summary,
                simulation_result=simulation_result,
                mitigations=mitigations,
                appeal_status=appeal_status,
            )

    def run_chronicle_chat(self, message: str, context_stats: Dict[str, Any]) -> Dict[str, Any]:
        sys_prompt = f"""
You are CHRONICLE, the interactive AI Governance Statistician inside AEGIS-HIA.
Answer the user's question concisely and rigorously using ONLY the numbers and facts in the active session telemetry.
If the user asks about math formulas, cite the exact formula and substituted values from `math_telemetry`.
If the user asks about compliance or next steps, reference the relevant global harness clause.

{GLOBAL_HARNESS_BLOCK}

Return ONLY JSON:
{{
  "reply": "Clear, insightful answer (2-4 sentences or concise bullets).",
  "cited_metrics": ["key=value"],
  "suggested_followups": ["Short follow-up question 1", "Short follow-up question 2"]
}}
"""
        user_prompt = f"Active Session Context:\n{json.dumps(context_stats, default=str)}\n\nUser Question: {message}"
        try:
            return self.llm.call_json(sys_prompt, user_prompt, temperature=0.2, task="narrative")
        except Exception as e:
            log.warning("Chronicle chat LLM failed (%s); using deterministic chat fallback.", e)
            return synthesize_chronicle_chat(message, context_stats)

    def run_full_analysis(
        self,
        scenario_text: str,
        user_context: Optional[Dict[str, Any]] = None,
        edge_causes: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        uctx = user_context or {}
        used_offline_fallback = False

        # 1. AGENT 1: SENTINEL (with deterministic fallback)
        try:
            s_raw = self.llm.call_json(
                SENTINEL_SYSTEM_PROMPT,
                f"Scenario:\n{scenario_text}\n\nUser-supplied context hints: {json.dumps(uctx, default=str)}",
                temperature=0.0,
                task="structured",
            )
        except Exception as e:
            log.warning("SENTINEL LLM failed (%s); switching to deterministic extraction fallback.", e)
            s_raw = heuristic_extract_scenario(scenario_text, uctx, edge_causes)
            used_offline_fallback = True

        title = str(s_raw.get("scenario_title") or "AI Deployment Governance Audit").strip()
        summary = str(s_raw.get("context_summary") or scenario_text[:240]).strip()
        benefit_cat = str(s_raw.get("benefit_category") or "REDUCED_PROCESSING_TIME").strip().upper()
        if benefit_cat not in VALID_BENEFIT_CATEGORIES:
            benefit_cat = "REDUCED_PROCESSING_TIME"

        raw_knobs = dict(s_raw.get("knobs") or {})
        if uctx.get("exposure_count"):
            raw_knobs["Exposure_Count"] = uctx["exposure_count"]

        clean_knobs, knob_warnings = self.engine.normalize_knobs(raw_knobs, "sentinel")
        clean_harms, harm_warnings = self.engine.normalize_harms(s_raw.get("harms"), "sentinel_harms")
        if not clean_harms:
            clean_harms, w_fb = self.engine.normalize_harms(
                [{
                    "harm_category": "UNJUSTIFIED_AUTOMATED_DECISION",
                    "confirmation_status": "SUSPECTED",
                    "levels": {"Nature": 3, "Magnitude": 3, "Scope": 3, "Duration": 3, "Reversibility": 3},
                }],
                "fallback_harm",
            )
            harm_warnings += w_fb

        # 2. AGENT 2: AEGIS-AUDITOR (with deterministic fallback)
        try:
            if used_offline_fallback:
                raise RuntimeError("Using deterministic auditor to match offline sentinel")
            auditor_input = {
                "scenario_text": scenario_text,
                "sentinel_knobs": clean_knobs,
                "sentinel_harms": clean_harms,
                "selected_edge_causes": edge_causes or [],
                "user_context": uctx,
            }
            a_raw = self.llm.call_json(
                AUDITOR_SYSTEM_PROMPT,
                json.dumps(auditor_input, default=str),
                temperature=0.0,
                task="structured",
            )
        except Exception as e:
            log.warning("AUDITOR LLM failed (%s); using deterministic mitigation fallback.", e)
            a_raw = heuristic_auditor_mitigations(clean_knobs)
            used_offline_fallback = True

        mit_knobs, mit_warnings = self.engine.normalize_mitigated_knobs(clean_knobs, a_raw.get("mitigated_knobs") or {})

        audit_passed = bool(a_raw.get("audit_passed", True))
        mismatch_reason = str(a_raw.get("mismatch_reason") or "").strip()
        override_harms, ov_warnings = self.engine.normalize_harms(a_raw.get("proposed_override_harms"), "auditor_override")
        if not override_harms:
            audit_passed = True
            override_harms = []

        # 3. AGENT 3: ARBITER (Deterministic HITL Gate)
        orig_h = self.engine.compute_noisy_or_harm(clean_harms)
        prop_h = self.engine.compute_noisy_or_harm(override_harms) if override_harms else orig_h
        delta_h = round(prop_h - orig_h, 4)
        requires_hitl = (not audit_passed) and bool(override_harms) and abs(delta_h) >= 0.05
        appeal_status = "PENDING_HUMAN_REVIEW" if requires_hitl else "AUTO_VERIFIED"

        arbiter_block = {
            "requires_human_approval": requires_hitl,
            "appeal_status": appeal_status,
            "original_h_eff": orig_h,
            "proposed_h_eff": prop_h,
            "delta_h_eff": delta_h,
            "arbiter_note": (
                f"AUDITOR flagged a severity discrepancy (Delta H_eff = {delta_h:+.4f}). Human sign-off required before overriding."
                if requires_hitl
                else "SENTINEL extraction verified by AUDITOR; deterministic baseline locked."
            ),
        }

        # 4. DETERMINISTIC MATH + ML SIMULATION
        sim = self.engine.simulate_counterfactual(
            baseline_knobs=clean_knobs,
            mitigated_knobs=mit_knobs,
            baseline_harms=clean_harms,
            benefit_category=benefit_cat,
            include_sensitivity=True,
            edge_causes=edge_causes,
            user_context=uctx,
        )

        # 5. AGENT 4: CHRONICLE (Groq primary -> Gemini -> deterministic brief)
        mitigations = a_raw.get("mitigations") or []
        explanation = self.run_chronicle_explainer(
            scenario_title=title,
            context_summary=summary,
            simulation_result=sim,
            mitigations=mitigations,
            appeal_status=appeal_status,
        )

        return {
            "scenario_title": title,
            "context_summary": summary,
            "benefit_category": benefit_cat,
            "agent_1_sentinel": {
                "knobs": clean_knobs,
                "harms": clean_harms,
                "warnings": knob_warnings + harm_warnings,
            },
            "agent_2_auditor": {
                "audit_passed": audit_passed,
                "mismatch_reason": mismatch_reason,
                "proposed_override_harms": override_harms,
                "mitigated_knobs": mit_knobs,
                "mitigations": mitigations,
                "warnings": mit_warnings + ov_warnings,
            },
            "agent_3_arbiter": arbiter_block,
            "simulation": sim,
            "agent_4_explanation": explanation,
            "_fallback_used": used_offline_fallback,
        }