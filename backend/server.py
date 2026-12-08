"""
AEGIS-HIA API (v2.2 — Hardened + Dual-Provider + Edge-Case Causes + Cohort Scale + Input Guard).
"""
import collections
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from .agents import FourAgentOrchestrator
    from .fallback_engine import synthesize_graph_explanation
    from .llm_client import LLMUnavailable
    from .math_engine import COHORT_GAMMA_FLOORS, EDGE_CAUSE_CATALOG
except ImportError:
    from agents import FourAgentOrchestrator
    from fallback_engine import synthesize_graph_explanation
    from llm_client import LLMUnavailable
    from math_engine import COHORT_GAMMA_FLOORS, EDGE_CAUSE_CATALOG

log = logging.getLogger("aegis.api")
BACKEND_DIR = Path(__file__).resolve().parent

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS",
        "https://aegis-v2-proto.vercel.app,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if o.strip()
]
ALLOWED_ORIGIN_REGEX = os.getenv("ALLOWED_ORIGIN_REGEX", r"https://aegis-v2-proto[-a-z0-9]*\.vercel\.app")
MAX_SCENARIO_CHARS = int(os.getenv("MAX_SCENARIO_CHARS", "1500"))
MAX_CHAT_CHARS = int(os.getenv("MAX_CHAT_CHARS", "500"))
MAX_JSON_CHARS = int(os.getenv("MAX_JSON_CHARS", "45000"))
MAX_HARMS = 10
MAX_MITIGATIONS = 8
GLOBAL_LLM_PER_MIN = int(os.getenv("RATE_GLOBAL_LLM_PER_MIN", "60"))
PRESET_CACHE_MODE = os.getenv("PRESET_CACHE_MODE", "fallback").lower()

app = FastAPI(
    title="AEGIS-HIA - AgenticX 2.0 API",
    description="4-Agent Counterfactual AI Governance & Multi-ML Risk-Benefit Engine",
    version="2.2.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

orch = FourAgentOrchestrator()


class SlidingWindowLimiter:
    def __init__(self) -> None:
        self._hits: Dict[str, collections.deque] = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window: float = 60.0):
        now = time.monotonic()
        with self._lock:
            dq = self._hits.setdefault(key, collections.deque())
            while dq and now - dq[0] > window:
                dq.popleft()
            if len(dq) >= limit:
                return False, max(1, int(window - (now - dq[0])) + 1)
            dq.append(now)
            if len(self._hits) > 5000:
                for k in [k for k, v in self._hits.items() if not v]:
                    self._hits.pop(k, None)
            return True, 0


limiter = SlidingWindowLimiter()


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def rate_limited(bucket: str, default_per_min: int, uses_llm: bool = True):
    limit = int(os.getenv(f"RATE_{bucket.upper()}_PER_MIN", str(default_per_min)))

    def dependency(request: Request) -> None:
        ip = _client_ip(request)
        ok, retry = limiter.check(f"{bucket}:{ip}", limit)
        if ok and uses_llm:
            ok, retry = limiter.check("global-llm", GLOBAL_LLM_PER_MIN)
        if not ok:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please wait a moment and retry.",
                headers={"Retry-After": str(retry)},
            )

    return dependency


RL_ANALYZE = Depends(rate_limited("analyze", 15))
RL_SIM = Depends(rate_limited("sim", 25))
RL_APPEAL = Depends(rate_limited("appeal", 20))
RL_EXPLAIN = Depends(rate_limited("explain", 20))
RL_CHAT = Depends(rate_limited("chat", 25))
RL_POLISH = Depends(rate_limited("polish", 25))
RL_SURFACE = Depends(rate_limited("surface", 25, uses_llm=False))


def _fail(e: Exception):
    if isinstance(e, HTTPException):
        raise e
    log.exception("Request failed")
    if isinstance(e, LLMUnavailable):
        raise HTTPException(status_code=503, detail="The AI service is temporarily busy. Please retry in a few seconds.")
    raise HTTPException(status_code=500, detail="Internal error while processing the request.")


def _norm(text: str) -> str:
    return " ".join((text or "").split()).lower()


def _check_harms(harms: Optional[List[Dict[str, Any]]], name: str) -> None:
    if harms is None:
        return
    if not isinstance(harms, list) or len(harms) == 0 or len(harms) > MAX_HARMS:
        raise HTTPException(status_code=422, detail=f"{name} must contain 1 to {MAX_HARMS} harm records.")


def _check_size(obj: Any, name: str) -> None:
    if len(json.dumps(obj, default=str)) > MAX_JSON_CHARS:
        raise HTTPException(status_code=413, detail=f"{name} payload is too large.")


def _load_cache() -> Dict[str, Any]:
    path = BACKEND_DIR / "preset_cache.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception:
        log.exception("preset_cache.json could not be read")
        return {}


PRESET_CACHE: Dict[str, Any] = _load_cache()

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
PRESET_BY_TEXT = {_norm(p["scenario"]): p["id"] for p in SCENARIO_PRESETS}


# ----------------------------------------------------------------------------- request models
class AnalyzeRequest(BaseModel):
    scenario_text: str
    fresh: bool = False
    user_context: Optional[Dict[str, Any]] = None   # {"exposure_count": 10000, "affected_cohorts": ["STUDENTS"]}
    edge_causes: Optional[List[Any]] = None          # [{"cause_id": "HALLUCINATION", "status": "PROBABLE"}, ...]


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
    user_context: Optional[Dict[str, Any]] = None
    edge_causes: Optional[List[Any]] = None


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
    user_context: Optional[Dict[str, Any]] = None
    edge_causes: Optional[List[Any]] = None


class SurfaceRequest(BaseModel):
    scenario_title: str
    baseline_knobs: Dict[str, Any]
    mitigated_knobs: Dict[str, Any]
    baseline_harms: List[Dict[str, Any]]
    benefit_category: str = "REDUCED_PROCESSING_TIME"
    user_context: Optional[Dict[str, Any]] = None
    edge_causes: Optional[List[Any]] = None


class ExplainGraphRequest(BaseModel):
    scenario_title: str
    surface_data: Dict[str, Any]


class ChatRequest(BaseModel):
    message: str
    context_stats: Dict[str, Any] = {}


class PolishRequest(BaseModel):
    text: str
    context_hint: str = "scenario"


# ----------------------------------------------------------------------------- endpoints
@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "llm_provider": orch.llm.provider,
        "model": orch.llm.active_model,
        "llm_configured": orch.llm.configured,
        "providers": {
            "groq": orch.llm.groq_configured,
            "gemini": orch.llm.gemini_configured,
        },
        "preset_cache_entries": len(PRESET_CACHE),
        "preset_cache_mode": PRESET_CACHE_MODE,
    }


@app.get("/api/presets")
def get_presets():
    return {"presets": SCENARIO_PRESETS}


@app.get("/api/edge-causes")
def get_edge_causes_and_cohorts():
    return {
        "edge_causes": [
            {"id": k, "label": v["label"], "standard_ref": v["standard_ref"], "base_severity": v["base_severity"]}
            for k, v in EDGE_CAUSE_CATALOG.items()
        ],
        "cohorts": [
            {"id": k, "label": v[0], "gamma_floor": v[1]}
            for k, v in COHORT_GAMMA_FLOORS.items()
        ],
    }


@app.get("/api/model-metrics")
def get_model_metrics():
    return orch.engine.metadata


def _cached_response(pid: str, source: str) -> Dict[str, Any]:
    entry = PRESET_CACHE[pid]
    result = dict(entry["result"])
    result["_meta"] = {"source": source, "model": entry.get("model"), "generated_at": entry.get("generated_at")}
    return result


@app.post("/api/polish-text", dependencies=[RL_POLISH])
def polish_text(req: PolishRequest):
    txt = (req.text or "").strip()
    if not txt:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if len(txt) > MAX_SCENARIO_CHARS:
        raise HTTPException(status_code=413, detail=f"Text too long (max {MAX_SCENARIO_CHARS} characters).")
    try:
        return orch.polish_input_text(txt, req.context_hint)
    except Exception as e:
        _fail(e)


@app.post("/api/analyze", dependencies=[RL_ANALYZE])
def analyze_scenario(req: AnalyzeRequest):
    text = (req.scenario_text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Scenario text cannot be empty.")
    if len(text) > MAX_SCENARIO_CHARS:
        raise HTTPException(status_code=413, detail=f"Scenario is too long (max {MAX_SCENARIO_CHARS} characters).")

    has_custom_modifiers = bool(req.user_context) or bool(req.edge_causes)
    pid = PRESET_BY_TEXT.get(_norm(text)) if not has_custom_modifiers else None

    if pid and pid in PRESET_CACHE and PRESET_CACHE_MODE == "first" and not req.fresh:
        return _cached_response(pid, "cache")
    try:
        result = orch.run_full_analysis(text, user_context=req.user_context, edge_causes=req.edge_causes)
        used_fb = result.pop("_fallback_used", False)
        result["_meta"] = {"source": "deterministic_fallback" if used_fb else "live","model": "deterministic-fallback" if used_fb else orch.llm.active_model,}
        return result
    except Exception as e:
        if pid and pid in PRESET_CACHE and PRESET_CACHE_MODE != "off":
            log.warning("Live analysis failed for preset %s; serving cache. Cause: %r", pid, e)
            return _cached_response(pid, "cache_fallback")
        _fail(e)


@app.post("/api/simulate-custom", dependencies=[RL_SIM])
def simulate_custom(req: CustomSimRequest):
    _check_harms(req.baseline_harms, "baseline_harms")
    _check_harms(req.mitigated_harms, "mitigated_harms")
    if len(req.mitigations) > MAX_MITIGATIONS:
        raise HTTPException(status_code=422, detail="Too many mitigations.")
    try:
        sim = orch.engine.simulate_counterfactual(
            baseline_knobs=req.baseline_knobs,
            mitigated_knobs=req.mitigated_knobs,
            baseline_harms=req.baseline_harms,
            mitigated_harms=req.mitigated_harms,
            benefit_category=req.benefit_category,
            edge_causes=req.edge_causes,
            user_context=req.user_context,
        )
        explanation = None
        if req.run_explainer:
            try:
                explanation = orch.run_chronicle_explainer(
                    scenario_title=req.scenario_title,
                    context_summary=req.context_summary,
                    simulation_result=sim,
                    mitigations=req.mitigations,
                    appeal_status="CUSTOM_STATISTICIAN_SIMULATION",
                )
            except Exception:
                log.exception("Chronicle explainer failed; returning numbers only")
        return {"simulation": sim, "agent_4_explanation": explanation}
    except Exception as e:
        _fail(e)


@app.post("/api/approve-appeal", dependencies=[RL_APPEAL])
def approve_appeal(req: AppealDecisionRequest):
    decision = (req.decision or "").strip().upper()
    if decision not in ("APPROVE", "REJECT"):
        raise HTTPException(status_code=422, detail="decision must be APPROVE or REJECT.")
    _check_harms(req.original_harms, "original_harms")
    _check_harms(req.proposed_override_harms, "proposed_override_harms")
    try:
        approved = decision == "APPROVE"
        active_harms = req.proposed_override_harms if approved else req.original_harms
        sim = orch.engine.simulate_counterfactual(
            baseline_knobs=req.baseline_knobs,
            mitigated_knobs=req.mitigated_knobs,
            baseline_harms=active_harms,
            benefit_category=req.benefit_category,
            edge_causes=req.edge_causes,
            user_context=req.user_context,
        )
        status = "HUMAN_APPROVED_OVERRIDE" if approved else "HUMAN_REJECTED_OVERRIDE"
        explanation = None
        try:
            explanation = orch.run_chronicle_explainer(
                scenario_title=req.scenario_title,
                context_summary=req.context_summary,
                simulation_result=sim,
                mitigations=req.mitigations,
                appeal_status=status,
            )
        except Exception:
            log.exception("Chronicle explainer failed after appeal decision")
        return {"appeal_status": status, "simulation": sim, "agent_4_explanation": explanation}
    except Exception as e:
        _fail(e)


@app.post("/api/surface-3d", dependencies=[RL_SURFACE])
def get_surface_3d(req: SurfaceRequest):
    _check_harms(req.baseline_harms, "baseline_harms")
    try:
        return orch.engine.generate_3d_surface(
            baseline_knobs=req.baseline_knobs,
            mitigated_knobs=req.mitigated_knobs,
            baseline_harms=req.baseline_harms,
            benefit_category=req.benefit_category,
            edge_causes=req.edge_causes,
            user_context=req.user_context,
        )
    except Exception as e:
        _fail(e)


@app.post("/api/explain-graph", dependencies=[RL_EXPLAIN])
def explain_graph(req: ExplainGraphRequest):
    _check_size(req.surface_data, "surface_data")
    system_prompt = """
You are CHRONICLE (Statistician Graph Interpreter) in AEGIS-HIA (AgenticX 2.0).
The user tapped a scenario-specific 3D Surface Mesh (X = AI-Only Work %, Y = Human Oversight Tier, Z = Utility U and Harm H_eff).
Use ONLY the numbers in the provided surface data. If a trend is flat or absent in the data, say so.
Return strict JSON:
{
  "what_mesh_represents": "1-2 sentences explaining the 3D topology for this scenario.",
  "why_downhill": "Explain where and why Utility drops / Harm spikes, only if the data shows it.",
  "why_uphill": "Explain which oversight + automation zone creates the peak Utility ridge.",
  "how_to_improve": "1-2 concrete parameter moves to climb higher on this surface."
}
"""
    try:
        return orch.llm.call_json(
        system_prompt,
        f"Scenario: {req.scenario_title[:200]}\n3D Surface Data:\n{json.dumps(req.surface_data, default=str)}",
        temperature=0.2,
        task="narrative",
        )
    except Exception:
        return synthesize_graph_explanation(req.scenario_title, req.surface_data)


@app.post("/api/chat", dependencies=[RL_CHAT])
def chat_advisor(req: ChatRequest):
    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    if len(msg) > MAX_CHAT_CHARS:
        raise HTTPException(status_code=413, detail=f"Message too long (max {MAX_CHAT_CHARS} characters).")
    _check_size(req.context_stats, "context_stats")
    try:
        return orch.run_chronicle_chat(msg, req.context_stats)
    except Exception as e:
        _fail(e)