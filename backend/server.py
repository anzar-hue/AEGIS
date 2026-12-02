from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from .agents import FourAgentOrchestrator
except ImportError:
    from agents import FourAgentOrchestrator

app = FastAPI(
    title="AEGIS-HIA — AgenticX 2.0 API",
    description="4-Agent Counterfactual AI Governance & Multi-ML Risk-Benefit Engine",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orch = FourAgentOrchestrator()

SCENARIO_PRESETS = [
    {
        "id": "ats-campus",
        "title": "Campus Placement & ATS Resume Screener",
        "sector": "Recruitment & HR",
        "scenario": (
            "An Indian campus placement portal uses an automated AI resume screener that rejects "
            "85% of tier-2 and tier-3 engineering graduates based on rigid keyword matching without "
            "human review, explanation, or an appeal process."
        ),
    },
    {
        "id": "hackathon-grading",
        "title": "AI Hackathon & Academic PPT Evaluator",
        "sector": "Education",
        "scenario": (
            "A national college hackathon deploys an autonomous LLM agent to grade 12,000 student "
            "PPT submissions with zero human moderation, causing inconsistent scores and disqualifying "
            "valid rural college teams with no appeal mechanism."
        ),
    },
    {
        "id": "upi-fintech",
        "title": "UPI & Digital Lending Fraud Freeze",
        "sector": "Finance & Insurance",
        "scenario": (
            "An automated fraud and credit-scoring model used by a digital lending app freezes "
            "accounts and rejects micro-loans for 40,000 gig delivery workers due to proxy location "
            "bias, with no human-in-the-loop review or fallback."
        ),
    },
    {
        "id": "dbt-scholarship",
        "title": "Scholarship & DBT Welfare e-KYC Portal",
        "sector": "Public Administration",
        "scenario": (
            "A state scholarship and DBT welfare portal uses an automated eligibility and biometric "
            "matching model that silently locks out 18,000 eligible students due to name-spelling "
            "mismatches, offering no transparency or grievance appeal."
        ),
    },
    {
        "id": "cloud-outage",
        "title": "Autonomous Cloud & Routing Agent Outage",
        "sector": "Software & IT",
        "scenario": (
            "An autonomous cloud configuration agent pushes an unverified routing update without "
            "a fallback mechanism or continuous monitoring, triggering a 9-hour enterprise portal "
            "outage across IT and banking workflows."
        ),
    },
]


class AnalyzeRequest(BaseModel):
    scenario_text: str


class CustomSimRequest(BaseModel):
    scenario_title: str = "Custom Counterfactual Simulation"
    context_summary: str = ""
    baseline_knobs: Dict[str, Any]
    mitigated_knobs: Dict[str, Any]
    baseline_harms: List[Dict[str, Any]]
    mitigated_harms: Optional[List[Dict[str, Any]]] = None
    benefit_category: str = "REDUCED_PROCESSING_TIME"
    mitigations: List[Dict[str, Any]] = []
    run_explainer: bool = True


class AppealDecisionRequest(BaseModel):
    decision: str
    scenario_title: str
    context_summary: str = ""
    baseline_knobs: Dict[str, Any]
    mitigated_knobs: Dict[str, Any]
    original_harms: List[Dict[str, Any]]
    proposed_override_harms: List[Dict[str, Any]]
    benefit_category: str = "REDUCED_PROCESSING_TIME"
    mitigations: List[Dict[str, Any]] = []


class SurfaceRequest(BaseModel):
    scenario_title: str
    baseline_knobs: Dict[str, Any]
    mitigated_knobs: Dict[str, Any]
    baseline_harms: List[Dict[str, Any]]
    benefit_category: str = "REDUCED_PROCESSING_TIME"


class ExplainGraphRequest(BaseModel):
    scenario_title: str
    surface_data: Dict[str, Any]


class ChatRequest(BaseModel):
    message: str
    context_stats: Dict[str, Any] = {}


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "llm_provider": orch.llm.provider,
        "model": orch.llm.active_model,
    }


@app.get("/api/presets")
def get_presets():
    return {"presets": SCENARIO_PRESETS}


@app.get("/api/model-metrics")
def get_model_metrics():
    return orch.engine.metadata


@app.post("/api/analyze")
def analyze_scenario(req: AnalyzeRequest):
    if not req.scenario_text.strip():
        raise HTTPException(status_code=400, detail="Scenario text cannot be empty.")
    try:
        return orch.run_full_analysis(req.scenario_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/simulate-custom")
def simulate_custom(req: CustomSimRequest):
    try:
        sim = orch.engine.simulate_counterfactual(
            baseline_knobs=req.baseline_knobs,
            mitigated_knobs=req.mitigated_knobs,
            baseline_harms=req.baseline_harms,
            mitigated_harms=req.mitigated_harms,
            benefit_category=req.benefit_category,
        )
        explanation = None
        if req.run_explainer:
            explanation = orch.run_chronicle_explainer(
                scenario_title=req.scenario_title,
                context_summary=req.context_summary,
                simulation_result=sim,
                mitigations=req.mitigations,
                appeal_status="CUSTOM_STATISTICIAN_SIMULATION",
            )
        return {"simulation": sim, "agent_4_explanation": explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/approve-appeal")
def approve_appeal(req: AppealDecisionRequest):
    try:
        approved = req.decision.upper() == "APPROVE"
        active_harms = req.proposed_override_harms if approved else req.original_harms
        sim = orch.engine.simulate_counterfactual(
            baseline_knobs=req.baseline_knobs,
            mitigated_knobs=req.mitigated_knobs,
            baseline_harms=active_harms,
            benefit_category=req.benefit_category,
        )
        status = "HUMAN_APPROVED_OVERRIDE" if approved else "HUMAN_REJECTED_OVERRIDE"
        explanation = orch.run_chronicle_explainer(
            scenario_title=req.scenario_title,
            context_summary=req.context_summary,
            simulation_result=sim,
            mitigations=req.mitigations,
            appeal_status=status,
        )
        return {
            "appeal_status": status,
            "simulation": sim,
            "agent_4_explanation": explanation,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/surface-3d")
def get_surface_3d(req: SurfaceRequest):
    try:
        return orch.engine.generate_3d_surface(
            baseline_knobs=req.baseline_knobs,
            mitigated_knobs=req.mitigated_knobs,
            baseline_harms=req.baseline_harms,
            benefit_category=req.benefit_category,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/explain-graph")
def explain_graph(req: ExplainGraphRequest):
    system_prompt = """
You are CHRONICLE (Statistician Graph Interpreter) in AEGIS-HIA (AgenticX 2.0).
The user tapped a scenario-specific 3D Surface Mesh (X = AI-Only Work %, Y = Human Oversight Tier, Z = Utility U and Harm H_eff).
Return strict JSON:
{
  "what_mesh_represents": "1-2 sentences explaining the 3D topology for this scenario.",
  "why_downhill": "Explain where and why Utility drops / Harm spikes (the over-automation cliff).",
  "why_uphill": "Explain which oversight + automation zone creates the peak Utility ridge.",
  "how_to_improve": "1-2 concrete parameter moves to climb higher on this surface."
}
"""
    try:
        return orch.llm.call_json(
            system_prompt,
            f"Scenario: {req.scenario_title}\n3D Surface Data:\n{req.surface_data}",
            temperature=0.2,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
def chat_advisor(req: ChatRequest):
    try:
        return orch.run_chronicle_chat(req.message, req.context_stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))