import React, { useEffect, useMemo, useRef, useState } from "react";
import Landing from "./Landing.jsx";

const API_BASE = (["localhost", "127.0.0.1"].includes(window.location.hostname)
  ? "http://127.0.0.1:8000"
  : import.meta.env.VITE_API_BASE || "https://aegis-kxs4.onrender.com"
).replace(/\/+$/, "");

const FALLBACK_EDGE_CAUSES = [
  { id: "PROMPT_INJECTION", label: "Prompt Injection / Goal Hijack", standard_ref: "OWASP ASI01 · NIST AI 600-1", base_severity: 0.65 },
  { id: "HALLUCINATION", label: "Hallucination / Confabulated Output", standard_ref: "NIST AI 600-1 Confabulation", base_severity: 0.55 },
  { id: "RECKLESS_AI_USE", label: "Reckless / Unsupervised AI Deployment", standard_ref: "EU AI Act Art. 14 · India MeitY", base_severity: 0.68 },
  { id: "TOOL_MISUSE", label: "Autonomous Tool / API Misuse", standard_ref: "OWASP ASI02 · ISO/IEC 42001", base_severity: 0.62 },
  { id: "CONTEXT_POISONING", label: "Memory / RAG Context Poisoning", standard_ref: "OWASP ASI06 · NIST AI RMF", base_severity: 0.58 },
  { id: "MODEL_DRIFT", label: "Distribution Shift / Silent Model Drift", standard_ref: "ISO/IEC 42001 A.9 · NIST Measure", base_severity: 0.50 },
  { id: "CASCADING_AGENT_FAILURE", label: "Cascading Multi-Agent Failure", standard_ref: "OWASP ASI08 · Fallback Control", base_severity: 0.64 },
  { id: "AUTOMATION_BIAS", label: "Human Reviewer Automation Bias", standard_ref: "OWASP ASI09 · EU AI Act Art. 14(4)", base_severity: 0.48 },
];

const FALLBACK_COHORTS = [
  { id: "CHILDREN", label: "Children & Minors", gamma_floor: 1.5 },
  { id: "MARGINALIZED", label: "Marginalized / Low-Income Citizens", gamma_floor: 1.5 },
  { id: "PATIENTS", label: "Healthcare Patients", gamma_floor: 1.45 },
  { id: "WOMEN", label: "Women & Protected Groups", gamma_floor: 1.35 },
  { id: "STUDENTS", label: "Students & Exam Applicants", gamma_floor: 1.3 },
  { id: "EMPLOYEES", label: "Workers & Job Candidates", gamma_floor: 1.25 },
  { id: "GENERAL_PUBLIC", label: "General Public", gamma_floor: 1.2 },
  { id: "COMPANIES", label: "Organizations & Enterprise B2B", gamma_floor: 1.1 },
];

const NAV_PAGES = [
  { id: "intake", step: "01", label: "Audit Intake" },
  { id: "verdict", step: "02", label: "Governance Verdict" },
  { id: "lab", step: "03", label: "Counterfactual Lab" },
  { id: "topology", step: "04", label: "3D Risk Topology" },
  { id: "telemetry", step: "05", label: "Benchmarks & Math" },
];

const KNOB_OPTIONS = {
  Human_Oversight_Level: ["NONE", "ON_REQUEST", "HUMAN_ON_LOOP", "HUMAN_IN_LOOP", "HUMAN_FINAL_DECISION"],
  Human_Appeal_Mechanism: ["NONE", "LIMITED", "FULL"],
  Fallback_Mechanism: ["NO", "YES"],
  Continuous_Monitoring: ["NO", "YES"],
  Independent_Audit: ["NO", "YES"],
  Transparency_Mechanism: ["NONE", "NOTICE_ONLY", "EXPLANATION_AVAILABLE"],
  Privacy_Safeguards: ["NONE", "BASIC", "STRONG"],
  Security_Controls: ["NONE", "BASIC", "STRONG"],
};

function tierBadgeClass(tier) {
  if (tier === 4) return "badge badge-rose";
  if (tier === 3) return "badge badge-amber";
  if (tier === 2) return "badge badge-blue";
  return "badge badge-emerald";
}

function Rows({ data }) {
  return Object.entries(data || {}).map(([k, v]) => (
    <div key={k} className="kv">
      <span style={{ color: "var(--text-secondary)" }}>{k.replace(/_/g, " ")}</span>
      {v && typeof v === "object" ? (
        <div className="kv-sub">
          <Rows data={v} />
        </div>
      ) : (
        <b className="mono">{String(v)}</b>
      )}
      {/r2|auc/i.test(k) && typeof v === "number" && <meter min="0" max="1" value={v} />}
    </div>
  ));
}

function formatNum(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

/* --------------------------------------------------------------------------
   Depth-Sorted 3D Surface Renderer (Zero External Dependencies)
   -------------------------------------------------------------------------- */
function Surface3DCanvas({ surfaceData, mode = "utility" }) {
  const canvasRef = useRef(null);
  const [rot, setRot] = useState({ yaw: -0.62, pitch: 0.48 });
  const dragRef = useRef({ active: false, x: 0, y: 0 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !surfaceData) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);

    const xVals = surfaceData.x_vals || [10, 25, 40, 55, 70, 85];
    const yLabels = surfaceData.y_labels || ["NONE", "ON_REQUEST", "HUMAN_ON_LOOP", "HUMAN_IN_LOOP"];
    const zGrid = mode === "harm" ? surfaceData.z_harm : surfaceData.z_utility;
    if (!zGrid || !zGrid.length) return;

    const allZ = zGrid.flat();
    const zMin = mode === "harm" ? 0.0 : Math.min(-0.6, ...allZ);
    const zMax = mode === "harm" ? 1.0 : Math.max(0.8, ...allZ);
    const zSpan = Math.max(0.01, zMax - zMin);

    const project = (nx, ny, nz) => {
      const cx = nx * 2 - 1;
      const cy = ny * 2 - 1;
      const cz = nz * 1.4 - 0.5;

      const cosY = Math.cos(rot.yaw);
      const sinY = Math.sin(rot.yaw);
      const x1 = cx * cosY - cy * sinY;
      const y1 = cx * sinY + cy * cosY;

      const cosP = Math.cos(rot.pitch);
      const sinP = Math.sin(rot.pitch);
      const y2 = y1 * cosP - cz * sinP;
      const z2 = y1 * sinP + cz * cosP;

      const scale = Math.min(W, H) * 0.34;
      const persp = 3.2 / (3.2 + y2 * 0.55);
      return {
        px: W * 0.5 + x1 * scale * persp,
        py: H * 0.56 - z2 * scale * persp,
      };
    };

    const rows = yLabels.length;
    const cols = xVals.length;
    const at = (r, c) => project(c / (cols - 1), r / (rows - 1), (zGrid[r][c] - zMin) / zSpan);

    // Base grid floor
    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 10; i++) {
      [
        [
          [i / 10, 0],
          [i / 10, 1],
        ],
        [
          [0, i / 10],
          [1, i / 10],
        ],
      ].forEach(([m, n]) => {
        const p = project(...m, 0);
        const q = project(...n, 0);
        ctx.beginPath();
        ctx.moveTo(p.px, p.py);
        ctx.lineTo(q.px, q.py);
        ctx.stroke();
      });
    }

    // Painter's algorithm depth-sorted faces
    const faces = [];
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const ids = [
          [r, c],
          [r, c + 1],
          [r + 1, c + 1],
          [r + 1, c],
        ];
        const nx = ((c + 0.5) / (cols - 1)) * 2 - 1;
        const ny = ((r + 0.5) / (rows - 1)) * 2 - 1;
        faces.push({
          pts: ids.map(([i, j]) => at(i, j)),
          avg: ids.reduce((t, [i, j]) => t + (zGrid[i][j] - zMin) / zSpan, 0) / 4,
          depth: nx * Math.sin(rot.yaw) + ny * Math.cos(rot.yaw),
        });
      }
    }

    faces
      .sort((m, n) => n.depth - m.depth)
      .forEach(({ pts, avg }) => {
        const good = mode === "harm" ? 1 - avg : avg;
        ctx.beginPath();
        pts.forEach((p, i) => (i ? ctx.lineTo(p.px, p.py) : ctx.moveTo(p.px, p.py)));
        ctx.closePath();
        ctx.fillStyle = `hsla(${Math.max(0, Math.min(1, good)) * 160}, 62%, 48%, 0.82)`;
        ctx.fill();
        ctx.strokeStyle = "rgba(8,12,20,0.72)";
        ctx.stroke();
      });

    // Axis labels
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px 'JetBrains Mono', monospace";
    xVals.forEach((xv, c) => {
      if (c === 0 || c === cols - 1 || c === 2) {
        const p = project(c / (cols - 1), 0, -0.08);
        ctx.fillText(`AI ${xv}%`, p.px - 22, p.py + 14);
      }
    });
    yLabels.forEach((yl, r) => {
      const p = project(0, r / (rows - 1), -0.05);
      ctx.fillText(yl.replace("HUMAN_", "H_"), p.px - 78, p.py + 4);
    });

    // Baseline & Mitigated Markers
    const drawMarker = (marker, color, label) => {
      if (!marker) return;
      const nx = Math.min(1, Math.max(0, (marker.x - xVals[0]) / Math.max(1, xVals[cols - 1] - xVals[0])));
      const yIdx = Math.max(0, yLabels.indexOf(marker.y));
      const ny = yIdx / Math.max(1, rows - 1);
      const rawZ = mode === "harm" ? marker.z_harm : marker.z_utility;
      const nz = (rawZ - zMin) / zSpan;
      const pt = project(nx, ny, nz);
      const basePt = project(nx, ny, 0);

      ctx.strokeStyle = color;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(basePt.px, basePt.py);
      ctx.lineTo(pt.px, pt.py);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(pt.px, pt.py, 5.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#f8fafc";
      ctx.font = "600 11px 'JetBrains Mono', monospace";
      ctx.fillText(`${label} (${Number(rawZ).toFixed(2)})`, pt.px + 8, pt.py - 6);
    };

    drawMarker(surfaceData.baseline_marker, "#f43f5e", "BASELINE");
    drawMarker(surfaceData.mitigated_marker, "#10b981", "MITIGATED");
  }, [surfaceData, mode, rot]);

  const onPointerDown = (e) => {
    dragRef.current = { active: true, x: e.clientX, y: e.clientY };
  };
  const onPointerMove = (e) => {
    if (!dragRef.current.active) return;
    const dx = e.clientX - dragRef.current.x;
    const dy = e.clientY - dragRef.current.y;
    dragRef.current = { active: true, x: e.clientX, y: e.clientY };
    setRot((prev) => ({
      yaw: prev.yaw + dx * 0.008,
      pitch: Math.max(0.1, Math.min(1.25, prev.pitch + dy * 0.008)),
    }));
  };
  const onPointerUp = () => {
    dragRef.current.active = false;
  };

  return (
    <div style={{ position: "relative", width: "100%", height: "390px", background: "#06090f", borderRadius: "6px", border: "1px solid var(--border-subtle)" }}>
      <canvas
        ref={canvasRef}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={onPointerUp}
        style={{ width: "100%", height: "100%", cursor: "grab", display: "block" }}
      />
      <div className="legend">
        <span>{mode === "harm" ? "High harm" : "Low utility"}</span>
        <i />
        <span>{mode === "harm" ? "Low harm" : "High utility"}</span>
        <button className="btn btn-sm" onClick={() => setRot({ yaw: -0.62, pitch: 0.48 })}>
          Reset view
        </button>
      </div>
      <div style={{ position: "absolute", bottom: 10, left: 12, fontSize: "11px", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
        Drag to rotate · X: AI-Only % · Y: Oversight · Z: {mode === "harm" ? "Effective Harm H_eff" : "Net Utility U"}
      </div>
    </div>
  );
}

/* --------------------------------------------------------------------------
   Main AEGIS-HIA V2 Application
   -------------------------------------------------------------------------- */
export default function App() {
  const [showLanding, setShowLanding] = useState(true);
  const [stage, setStage] = useState(-1);
  const [activePage, setActivePage] = useState("intake");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  // Backend metadata & catalogs
  const [health, setHealth] = useState(null);
  const [presets, setPresets] = useState([]);
  const [edgeCatalog, setEdgeCatalog] = useState(FALLBACK_EDGE_CAUSES);
  const [cohortCatalog, setCohortCatalog] = useState(FALLBACK_COHORTS);
  const [mlMetrics, setMlMetrics] = useState(null);

  // Page 01: Intake state
  const [scenarioText, setScenarioText] = useState("");
  const [selectedPresetId, setSelectedPresetId] = useState(null);
  const [forceFresh, setForceFresh] = useState(false);
  const [exposureCount, setExposureCount] = useState(1000);
  const [selectedCohorts, setSelectedCohorts] = useState([]);
  const [selectedEdges, setSelectedEdges] = useState([]);
  const [customCauseInput, setCustomCauseInput] = useState("");
  const [polishNotes, setPolishNotes] = useState([]);
  const [polishing, setPolishing] = useState(false);

  // Active Audit & Session History
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [auditData, setAuditData] = useState(null);
  const [sessionHistory, setSessionHistory] = useState([]);

  // Page 03: Counterfactual Lab state
  const [labKnobs, setLabKnobs] = useState(null);
  const [prevLabSnapshot, setPrevLabSnapshot] = useState(null);
  const [diffLog, setDiffLog] = useState(null);
  const [simulating, setSimulating] = useState(false);
  const [flashKey, setFlashKey] = useState(0);

  // Page 04: 3D Topology state
  const [surfaceData, setSurfaceData] = useState(null);
  const [surfaceMode, setSurfaceMode] = useState("utility");
  const [graphExplanation, setGraphExplanation] = useState(null);
  const [loadingSurface, setLoadingSurface] = useState(false);

  // Global Floating Ask Chronicle state
  const [chatOpen, setChatOpen] = useState(false);
  const [chatInput, setChatInput] = useState("");
  const [chatMessages, setChatMessages] = useState([
    {
      role: "assistant",
      text: "I am CHRONICLE, your deterministic governance statistician. Ask me about any score, formula, or compliance standard on the active screen.",
      cited: [],
    },
  ]);
  const [chatLoading, setChatLoading] = useState(false);

  // Safe Tab shortcut: only when idle on body inside workspace
  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === "Tab" && !e.shiftKey && document.activeElement === document.body && !showLanding) {
        e.preventDefault();
        setActivePage((prev) => (prev === "telemetry" ? "verdict" : "telemetry"));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showLanding]);

  // Initial load: health, presets, edge causes, ML metadata
  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth({ status: "offline" }));

    fetch(`${API_BASE}/api/presets`)
      .then((r) => r.json())
      .then((d) => {
        const list = d.presets || [];
        setPresets(list);
        if (list.length > 0 && !scenarioText) {
          setSelectedPresetId(list[0].id);
          setScenarioText(list[0].scenario);
        }
      })
      .catch(() => {});

    fetch(`${API_BASE}/api/edge-causes`)
      .then((r) => r.json())
      .then((d) => {
        if (d.edge_causes?.length) setEdgeCatalog(d.edge_causes);
        if (d.cohorts?.length) setCohortCatalog(d.cohorts);
      })
      .catch(() => {});

    fetch(`${API_BASE}/api/model-metrics`)
      .then((r) => r.json())
      .then(setMlMetrics)
      .catch(() => {});
  }, []);

  const effectiveGammaPreview = useMemo(() => {
    let g = 1.25;
    selectedCohorts.forEach((cid) => {
      const found = cohortCatalog.find((c) => c.id === cid);
      if (found && found.gamma_floor > g) g = found.gamma_floor;
    });
    return g.toFixed(2);
  }, [selectedCohorts, cohortCatalog]);

  const activeUserContext = useMemo(() => {
    const ctx = {};
    if (exposureCount && Number(exposureCount) !== 1000) ctx.exposure_count = Number(exposureCount);
    if (selectedCohorts.length > 0) ctx.affected_cohorts = selectedCohorts;
    return Object.keys(ctx).length > 0 ? ctx : null;
  }, [exposureCount, selectedCohorts]);

  const toggleCohort = (id) => {
    setSelectedCohorts((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const toggleEdgeCause = (cause) => {
    setSelectedEdges((prev) => {
      const idx = prev.findIndex((x) => x.cause_id === cause.id);
      if (idx === -1) return [...prev, { cause_id: cause.id, label: cause.label, status: "PROBABLE" }];
      if (prev[idx].status === "PROBABLE") {
        const copy = [...prev];
        copy[idx] = { ...copy[idx], status: "CONFIRMED" };
        return copy;
      }
      return prev.filter((x) => x.cause_id !== cause.id);
    });
  };

  const addCustomConfirmedCause = () => {
    const label = customCauseInput.trim();
    if (!label) return;
    const cid = "CUSTOM_" + label.toUpperCase().replace(/[^A-Z0-9]+/g, "_").slice(0, 24);
    setSelectedEdges((prev) => [...prev, { cause_id: cid, label, status: "CONFIRMED" }]);
    setCustomCauseInput("");
  };

  const handlePolishText = async () => {
    if (!scenarioText.trim()) return;
    setPolishing(true);
    setPolishNotes([]);
    try {
      const res = await fetch(`${API_BASE}/api/polish-text`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: scenarioText, context_hint: "deployment_scenario" }),
      });
      const data = await res.json();
      if (res.ok && data.polished_text) {
        setScenarioText(data.polished_text.slice(0, 1500));
        setSelectedPresetId(null);
        setPolishNotes(data.changes_made || ["Text clarified for structured extraction."]);
      }
    } catch {
      setPolishNotes(["Offline: kept original text."]);
    } finally {
      setPolishing(false);
    }
  };

  // Core Run: /api/analyze
  const runAudit = async (overrideText = null) => {
    const textToRun = (overrideText ?? scenarioText).trim();
    if (!textToRun) return;
    setLoading(true);
    setStage(0);
    const timer = setInterval(() => setStage((n) => Math.min(n + 1, 3)), 1400);
    setErrorMsg("");
    setSurfaceData(null);
    setGraphExplanation(null);
    setDiffLog(null);

    const snapshotExposure = exposureCount;
    const snapshotCohorts = [...selectedCohorts];
    const snapshotEdges = [...selectedEdges];

    try {
      const res = await fetch(`${API_BASE}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario_text: textToRun,
          fresh: forceFresh,
          user_context: activeUserContext,
          edge_causes: snapshotEdges.length > 0 ? snapshotEdges : null,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `Server returned ${res.status}`);

      setAuditData(data);
      setLabKnobs({ ...(data.agent_2_auditor?.mitigated_knobs || data.agent_1_sentinel?.knobs || {}) });
      setPrevLabSnapshot(null);
      setSessionHistory((prev) => [
        {
          id: Date.now(),
          title: data.scenario_title,
          tier: data.simulation?.mitigated?.clearance?.display || "TIER 2",
          hEff: data.simulation?.mitigated?.rubric_h_eff,
          data,
          savedModifiers: {
            exposureCount: snapshotExposure,
            selectedCohorts: snapshotCohorts,
            selectedEdges: snapshotEdges,
          },
        },
        ...prev.slice(0, 7),
      ]);
      setActivePage("verdict");
    } catch (err) {
      setErrorMsg(err.message || "Failed to connect to AEGIS backend.");
    } finally {
      clearInterval(timer);
      setStage(-1);
      setLoading(false);
    }
  };

  const handleAppealDecision = async (decision) => {
    if (!auditData) return;
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/approve-appeal`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision,
          scenario_title: auditData.scenario_title,
          context_summary: auditData.context_summary,
          baseline_knobs: auditData.agent_1_sentinel.knobs,
          mitigated_knobs: labKnobs || auditData.agent_2_auditor.mitigated_knobs,
          original_harms: auditData.agent_1_sentinel.harms,
          proposed_override_harms: auditData.agent_2_auditor.proposed_override_harms,
          benefit_category: auditData.benefit_category,
          mitigations: auditData.agent_2_auditor.mitigations || [],
          user_context: activeUserContext,
          edge_causes: selectedEdges.length > 0 ? selectedEdges : null,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Appeal update failed");
      setAuditData((prev) => ({
        ...prev,
        agent_3_arbiter: {
          ...prev.agent_3_arbiter,
          requires_human_approval: false,
          appeal_status: data.appeal_status,
        },
        simulation: data.simulation,
        agent_4_explanation: data.agent_4_explanation || prev.agent_4_explanation,
      }));
      setFlashKey((k) => k + 1);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  };

  const runCustomSimulation = async (customKnobOverride = null) => {
    if (!auditData) return;
    const nextKnobs = customKnobOverride || labKnobs;
    const beforeKnobs = prevLabSnapshot || auditData.agent_2_auditor?.mitigated_knobs || auditData.agent_1_sentinel?.knobs;
    const beforeSim = auditData.simulation;

    setSimulating(true);
    try {
      const res = await fetch(`${API_BASE}/api/simulate-custom`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario_title: auditData.scenario_title,
          context_summary: auditData.context_summary,
          baseline_knobs: auditData.agent_1_sentinel.knobs,
          mitigated_knobs: nextKnobs,
          baseline_harms: auditData.agent_1_sentinel.harms,
          benefit_category: auditData.benefit_category,
          mitigations: auditData.agent_2_auditor?.mitigations || [],
          run_explainer: true,
          user_context: activeUserContext,
          edge_causes: selectedEdges.length > 0 ? selectedEdges : null,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Simulation failed");

      const changes = [];
      Object.keys(nextKnobs).forEach((k) => {
        if (String(beforeKnobs?.[k]) !== String(nextKnobs[k])) {
          changes.push(`${k}: ${beforeKnobs?.[k]} → ${nextKnobs[k]}`);
        }
      });
      const oldH = beforeSim?.mitigated?.rubric_h_eff ?? 0;
      const newH = data.simulation?.mitigated?.rubric_h_eff ?? 0;
      const oldU = beforeSim?.mitigated?.utility?.utility ?? 0;
      const newU = data.simulation?.mitigated?.utility?.utility ?? 0;

      setDiffLog({
        knobs: changes.length > 0 ? changes : ["Re-evaluated with current control configuration"],
        hShift: `${oldH.toFixed(4)} → ${newH.toFixed(4)} (${newH - oldH >= 0 ? "+" : ""}${(newH - oldH).toFixed(4)})`,
        uShift: `${oldU >= 0 ? "+" : ""}${oldU.toFixed(4)} → ${newU >= 0 ? "+" : ""}${newU.toFixed(4)} (${newU - oldU >= 0 ? "+" : ""}${(newU - oldU).toFixed(4)})`,
        reason:
          newH < oldH
            ? "Added safeguards lowered rubric axis levels and/or ML risk ratio, reducing Noisy-OR compound harm."
            : newH > oldH
            ? "Relaxed safeguards or higher AI-only automation increased predicted severity and convex harm penalty."
            : "Net harm remained constant; utility shifted via ML benefit prediction.",
      });

      setPrevLabSnapshot({ ...nextKnobs });
      setLabKnobs({ ...nextKnobs });
      setAuditData((prev) => ({
        ...prev,
        simulation: data.simulation,
        agent_4_explanation: data.agent_4_explanation || prev.agent_4_explanation,
      }));
      setSurfaceData(null);
      setFlashKey((k) => k + 1);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setSimulating(false);
    }
  };

  const applyFastestEscalationFix = () => {
    const fix = auditData?.simulation?.escalation_analysis?.fastest_single_knob_fix;
    if (!fix || !labKnobs) return;
    const updated = { ...labKnobs, [fix.knob]: fix.recommended_value };
    setLabKnobs(updated);
    setActivePage("lab");
    runCustomSimulation(updated);
  };

  const load3DSurface = async () => {
    if (!auditData) return;
    setLoadingSurface(true);
    try {
      const res = await fetch(`${API_BASE}/api/surface-3d`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario_title: auditData.scenario_title,
          baseline_knobs: auditData.agent_1_sentinel.knobs,
          mitigated_knobs: labKnobs || auditData.agent_2_auditor.mitigated_knobs,
          baseline_harms: auditData.agent_1_sentinel.harms,
          benefit_category: auditData.benefit_category,
          user_context: activeUserContext,
          edge_causes: selectedEdges.length > 0 ? selectedEdges : null,
        }),
      });
      const surf = await res.json();
      if (res.ok) {
        setSurfaceData(surf);
        const expRes = await fetch(`${API_BASE}/api/explain-graph`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ scenario_title: auditData.scenario_title, surface_data: surf }),
        });
        if (expRes.ok) setGraphExplanation(await expRes.json());
      }
    } catch {
      setErrorMsg("Could not load the 3D risk surface. Check backend connection and retry.");
    } finally {
      setLoadingSurface(false);
    }
  };

  useEffect(() => {
    if (activePage === "topology" && auditData && !surfaceData && !loadingSurface) {
      load3DSurface();
    }
  }, [activePage, auditData]);

  const pageSuggestions = useMemo(() => {
    if (!auditData) {
      return ["How does Zero-LLM-Math prevent hallucinations?", "Compare AEGIS-HIA against NIST AI RMF & EU AI Act."];
    }
    if (activePage === "verdict") {
      return ["Why did H_eff land at this exact clearance tier?", "Which global governance harness applies most here?"];
    }
    if (activePage === "lab") {
      return ["How do I achieve a Pareto improvement here?", "Explain the +/-1-level sensitivity band."];
    }
    if (activePage === "topology") {
      return ["Where is the over-automation cliff on this 3D surface?", "Why does HUMAN_IN_LOOP shift the utility ridge?"];
    }
    return ["Walk me through the substituted q=2 and Noisy-OR numbers.", "How strong is the Escalation Logistic Regression AUC?"];
  }, [activePage, auditData]);

  const sendChatMessage = async (promptOverride = null) => {
    const msg = (promptOverride ?? chatInput).trim();
    if (!msg) return;
    setChatMessages((prev) => [...prev, { role: "user", text: msg }]);
    if (!promptOverride) setChatInput("");
    setChatLoading(true);
    try {
      const contextStats = auditData
        ? {
            active_page: activePage,
            scenario_title: auditData.scenario_title,
            simulation: auditData.simulation,
            mitigations: auditData.agent_2_auditor?.mitigations,
          }
        : { active_page: activePage, note: "No scenario audited yet." };

      const res = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: msg, context_stats: contextStats }),
      });
      const data = await res.json();
      setChatMessages((prev) => [
        ...prev,
        { role: "assistant", text: data.reply || "No response returned.", cited: data.cited_metrics || [] },
      ]);
    } catch {
      setChatMessages((prev) => [
        ...prev,
        { role: "assistant", text: "Connection interrupted while reaching Chronicle.", cited: [] },
      ]);
    } finally {
      setChatLoading(false);
    }
  };

  const sim = auditData?.simulation;
  const base = sim?.baseline;
  const mit = sim?.mitigated;
  const delta = sim?.delta;
  const esc = sim?.escalation_analysis;
  const exp = auditData?.agent_4_explanation;
  const mathTel = sim?.math_telemetry;

  if (showLanding) {
    return (
      <Landing
        presets={presets}
        onLaunch={(p) => {
          if (p) {
            setSelectedPresetId(p.id);
            setScenarioText(p.scenario);
            setPolishNotes([]);
          }
          setActivePage("intake");
          setShowLanding(false);
        }}
      />
    );
  }

  return (
    <div className="app-shell" data-theme={activePage}>
      {/* Collapsible Left Command Rail */}
      <aside className={`sidebar ${sidebarCollapsed ? "collapsed" : ""}`}>
        <div className="sidebar-header">
          <div className="brand-mark" onClick={() => setShowLanding(true)} style={{ cursor: "pointer" }} title="Return to Overview Showcase">
            <div className="brand-badge">Æ</div>
            {!sidebarCollapsed && (
              <div>
                <div style={{ fontWeight: 700, fontSize: "13px", letterSpacing: "0.03em", fontFamily: "var(--font-display)" }}>AEGIS-HIA</div>
                <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>Governance Arena</div>
              </div>
            )}
          </div>
          <button
            className="btn btn-sm"
            onClick={() => setSidebarCollapsed((c) => !c)}
            title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            style={{ padding: "4px 7px" }}
          >
            {sidebarCollapsed ? "»" : "«"}
          </button>
        </div>

        <nav className="nav-list">
          {NAV_PAGES.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${activePage === item.id ? "active" : ""}`}
              onClick={() => setActivePage(item.id)}
              title={item.label}
            >
              <span className="nav-step">{item.step}</span>
              {!sidebarCollapsed && <span>{item.label}</span>}
            </button>
          ))}
        </nav>

        {/* Session Run History (restores saved cohorts & edge causes cleanly) */}
        {!sidebarCollapsed && (
          <div style={{ padding: "12px", borderTop: "1px solid var(--border-subtle)", marginTop: "auto", overflowY: "auto" }}>
            <div style={{ fontSize: "11px", fontFamily: "var(--font-mono)", color: "var(--text-muted)", marginBottom: "8px" }}>
              SESSION RUNS ({sessionHistory.length})
            </div>
            {sessionHistory.length === 0 ? (
              <div style={{ fontSize: "12px", color: "var(--text-muted)" }}>No audits executed yet.</div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                {sessionHistory.map((run) => (
                  <button
                    key={run.id}
                    className="card-elevated"
                    onClick={() => {
                      setAuditData(run.data);
                      setSurfaceData(null);
                      setGraphExplanation(null);
                      setDiffLog(null);
                      setPrevLabSnapshot(null);
                      setLabKnobs({ ...(run.data.agent_2_auditor?.mitigated_knobs || {}) });
                      if (run.savedModifiers) {
                        setExposureCount(run.savedModifiers.exposureCount);
                        setSelectedCohorts(run.savedModifiers.selectedCohorts);
                        setSelectedEdges(run.savedModifiers.selectedEdges);
                      }
                      setActivePage("verdict");
                    }}
                    style={{ textAlign: "left", cursor: "pointer", padding: "8px 10px" }}
                  >
                    <div style={{ fontSize: "12px", fontWeight: 600, color: "var(--text-primary)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                      {run.title}
                    </div>
                    <div style={{ fontSize: "11px", fontFamily: "var(--font-mono)", color: "var(--text-secondary)", marginTop: "2px" }}>
                      {run.tier} · H={formatNum(run.hEff, 2)}
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </aside>

      {/* Main Content Workspace */}
      <div className="workspace">
        <header className="topbar">
          <div style={{ display: "flex", alignItems: "center", gap: "10px", minWidth: 0 }}>
            <span className="badge badge-blue">
              {NAV_PAGES.find((p) => p.id === activePage)?.step} · {NAV_PAGES.find((p) => p.id === activePage)?.label}
            </span>
            {auditData && (
              <span style={{ fontWeight: 600, fontSize: "13.5px", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                {auditData.scenario_title}
              </span>
            )}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "8px", flexShrink: 0 }}>
            {auditData?._meta?.source && (
              <span className={`badge ${auditData._meta.source === "live" ? "badge-emerald" : "badge-amber"}`}>
                {auditData._meta.source.toUpperCase()}
              </span>
            )}
            <button className="btn btn-sm" onClick={() => setActivePage("telemetry")} title="Shortcut: Tab">
              Math Trace [Tab]
            </button>
            <span className={`badge ${health?.status === "ok" ? "badge-emerald" : "badge-rose"}`}>
              {health?.status === "ok" ? `API ONLINE (${health.llm_provider})` : health ? "API OFFLINE" : "API CHECKING"}
            </span>
          </div>
        </header>

        <main className="content-scroll">
          <div className="container">
            {stage >= 0 && (
              <div className="pipeline" role="status">
                {["01 · SENTINEL Extracting", "02 · Math & ML Scoring", "03 · AUDITOR Challenging", "04 · CHRONICLE Brief"].map((t, i) => (
                  <span key={t} className={i <= stage ? "on" : ""}>
                    {t}
                  </span>
                ))}
              </div>
            )}

            {errorMsg && (
              <div className="card" style={{ borderColor: "rgba(244, 63, 94, 0.5)", background: "rgba(244, 63, 94, 0.08)", color: "#fda4af" }}>
                <strong>Error:</strong> {errorMsg}
              </div>
            )}

            {/* ==============================================================
                PAGE 01: AUDIT INTAKE
               ============================================================== */}
            {activePage === "intake" && (
              <>
                <div className="card">
                  <div className="section-title">
                    <span>1. Select Benchmark Scenario or Draft Custom Deployment</span>
                    <span className="mono" style={{ fontSize: "11px" }}>
                      {scenarioText.length} / 1500 chars
                    </span>
                  </div>

                  <div style={{ display: "flex", flexWrap: "wrap", gap: "7px", marginBottom: "11px" }}>
                    {presets.map((p) => (
                      <button
                        key={p.id}
                        className={`btn btn-sm ${selectedPresetId === p.id ? "btn-primary" : ""}`}
                        onClick={() => {
                          setSelectedPresetId(p.id);
                          setScenarioText(p.scenario);
                          setPolishNotes([]);
                        }}
                      >
                        <span>{p.title}</span>
                        <span style={{ opacity: 0.72, fontSize: "11px" }}>({p.sector})</span>
                      </button>
                    ))}
                  </div>

                  <textarea
                    className="textarea"
                    maxLength={1500}
                    value={scenarioText}
                    onChange={(e) => {
                      setScenarioText(e.target.value);
                      setSelectedPresetId(null);
                    }}
                    placeholder="Describe the AI deployment, automation percentage, human oversight, affected group, and failure modes..."
                  />

                  <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: "10px", marginTop: "9px" }}>
                    <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                      <button className="btn btn-sm" onClick={handlePolishText} disabled={polishing || !scenarioText.trim()}>
                        {polishing ? "Polishing..." : "Polish & Clarify Draft"}
                      </button>
                      <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "12px", color: "var(--text-secondary)", cursor: "pointer" }}>
                        <input type="checkbox" checked={forceFresh} onChange={(e) => setForceFresh(e.target.checked)} />
                        Force fresh live LLM run
                      </label>
                    </div>
                    {polishNotes.length > 0 && <span className="badge badge-blue">{polishNotes[0]}</span>}
                  </div>
                </div>

                <div className="grid-2">
                  <div className="card">
                    <div className="section-title">
                      <span>2. Affected Scale & Stakeholder Cohorts</span>
                      <span className="badge badge-amber">γ = {effectiveGammaPreview}</span>
                    </div>
                    <div style={{ marginBottom: "10px" }}>
                      <label style={{ display: "block", fontSize: "12px", color: "var(--text-secondary)", marginBottom: "5px" }}>
                        Expected Affected People / Records:
                      </label>
                      <div style={{ display: "flex", gap: "6px", flexWrap: "wrap" }}>
                        {[100, 1000, 10000, 50000, 250000].map((num) => (
                          <button
                            key={num}
                            className={`btn btn-sm mono ${Number(exposureCount) === num ? "btn-primary" : ""}`}
                            onClick={() => setExposureCount(num)}
                          >
                            {num.toLocaleString()}
                          </button>
                        ))}
                        <input
                          type="number"
                          className="input mono"
                          style={{ width: "110px", padding: "5px 8px" }}
                          value={exposureCount}
                          min={1}
                          onChange={(e) => setExposureCount(e.target.value)}
                        />
                      </div>
                    </div>

                    <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginBottom: "5px" }}>
                      Affected Stakeholder Groups (scales vulnerability penalty γ in U):
                    </div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: "6px" }}>
                      {cohortCatalog.map((c) => {
                        const active = selectedCohorts.includes(c.id);
                        return (
                          <button key={c.id} className={`btn btn-sm ${active ? "btn-primary" : ""}`} onClick={() => toggleCohort(c.id)}>
                            {c.label} <span className="mono" style={{ opacity: 0.72 }}>γ≥{c.gamma_floor}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="card">
                    <div className="section-title">
                      <span>3. Probable & Confirmed Edge-Case Causes</span>
                      <span className="mono" style={{ fontSize: "11px" }}>Click: Probable (0.25) → Confirmed (1.0)</span>
                    </div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: "6px", marginBottom: "10px" }}>
                      {edgeCatalog.map((ec) => {
                        const sel = selectedEdges.find((x) => x.cause_id === ec.id);
                        return (
                          <button
                            key={ec.id}
                            className={`btn btn-sm ${
                              sel?.status === "CONFIRMED" ? "btn-rose" : sel?.status === "PROBABLE" ? "btn-amber" : ""
                            }`}
                            onClick={() => toggleEdgeCause(ec)}
                            title={ec.standard_ref}
                          >
                            <span>{ec.label}</span>
                            {sel && <span className="mono">[{sel.status}]</span>}
                          </button>
                        );
                      })}
                    </div>

                    <div style={{ display: "flex", gap: "8px" }}>
                      <input
                        type="text"
                        className="input"
                        placeholder="Add confirmed root cause (e.g., Unvalidated third-party OCR API)..."
                        value={customCauseInput}
                        onChange={(e) => setCustomCauseInput(e.target.value)}
                        onKeyDown={(e) => e.key === "Enter" && addCustomConfirmedCause()}
                      />
                      <button className="btn btn-sm" onClick={addCustomConfirmedCause}>
                        + Add
                      </button>
                    </div>
                    {selectedEdges.some((e) => e.cause_id.startsWith("CUSTOM_")) && (
                      <div style={{ display: "flex", flexWrap: "wrap", gap: "6px", marginTop: "8px" }}>
                        {selectedEdges
                          .filter((e) => e.cause_id.startsWith("CUSTOM_"))
                          .map((e) => (
                            <span key={e.cause_id} className="badge badge-rose">
                              {e.label} [CONFIRMED]
                            </span>
                          ))}
                      </div>
                    )}
                  </div>
                </div>

                <div style={{ display: "flex", justifyContent: "flex-end" }}>
                  <button
                    className="btn btn-primary"
                    style={{ padding: "10px 22px", fontSize: "13.5px" }}
                    onClick={() => runAudit()}
                    disabled={loading || !scenarioText.trim()}
                  >
                    {loading ? "Running 4-Agent Audit..." : "Run Governance Audit →"}
                  </button>
                </div>
              </>
            )}

            {/* Empty State Guard */}
            {activePage !== "intake" && activePage !== "telemetry" && !auditData && (
              <div className="card" style={{ textAlign: "center", padding: "42px 24px" }}>
                <div style={{ fontSize: "15px", fontWeight: 600, marginBottom: "8px" }}>No Active Governance Audit</div>
                <div style={{ color: "var(--text-secondary)", marginBottom: "16px" }}>
                  Run an audit from Intake first to populate deterministic harm, utility, counterfactuals, and 3D topology.
                </div>
                <button className="btn btn-primary" onClick={() => setActivePage("intake")}>
                  Go to 01 · Audit Intake
                </button>
              </div>
            )}

            {/* ==============================================================
                PAGE 02: GOVERNANCE VERDICT
               ============================================================== */}
            {activePage === "verdict" && auditData && sim && (
              <>
                {auditData.agent_3_arbiter?.requires_human_approval && (
                  <div className="card" style={{ borderColor: "rgba(245, 158, 11, 0.5)", background: "rgba(245, 158, 11, 0.08)" }}>
                    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: "12px" }}>
                      <div>
                        <div style={{ fontWeight: 700, color: "#fbbf24", marginBottom: "4px" }}>
                          ARBITER HITL APPEAL GATE · HUMAN SIGN-OFF REQUIRED
                        </div>
                        <div style={{ fontSize: "13px", color: "var(--text-primary)" }}>
                          {auditData.agent_2_auditor?.mismatch_reason || auditData.agent_3_arbiter?.arbiter_note}
                        </div>
                        <div className="mono" style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "4px" }}>
                          Sentinel H_eff = {formatNum(auditData.agent_3_arbiter.original_h_eff)} vs Auditor Proposed H_eff ={" "}
                          {formatNum(auditData.agent_3_arbiter.proposed_h_eff)}
                        </div>
                      </div>
                      <div style={{ display: "flex", gap: "8px" }}>
                        <button className="btn btn-emerald" onClick={() => handleAppealDecision("APPROVE")} disabled={loading}>
                          Approve Override
                        </button>
                        <button className="btn btn-rose" onClick={() => handleAppealDecision("REJECT")} disabled={loading}>
                          Reject Override
                        </button>
                      </div>
                    </div>
                  </div>
                )}

                <div key={flashKey} className="grid-4 flash-updated">
                  <div className="card card-kpi">
                    <div style={{ fontSize: "11px", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>FRONTIER CLEARANCE</div>
                    <div style={{ marginTop: "8px" }}>
                      <span className={tierBadgeClass(mit.clearance?.tier)} style={{ fontSize: "13px", padding: "5px 10px" }}>
                        {mit.clearance?.display}
                      </span>
                    </div>
                    <div style={{ fontSize: "12px", color: "var(--text-secondary)", marginTop: "8px" }}>
                      Baseline: {base.clearance?.display} · <span className="mono">{mit.clearance?.rule_fired}</span>
                    </div>
                  </div>

                  <div className="card card-kpi">
                    <div style={{ fontSize: "11px", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>EFFECTIVE HARM (H_eff)</div>
                    <div className="mono" style={{ fontSize: "21px", fontWeight: 700, marginTop: "4px" }}>
                      {formatNum(base.rubric_h_eff)} → <span style={{ color: "#34d399" }}>{formatNum(mit.rubric_h_eff)}</span>
                    </div>
                    <div className="mono" style={{ fontSize: "11.5px", color: "var(--text-secondary)", marginTop: "6px" }}>
                      Arch: {formatNum(base.h_arch, 3)} · Edge: {formatNum(base.h_edge, 3)} ({delta.risk_reduction_pct > 0 ? `-${delta.risk_reduction_pct}%` : `${delta.risk_reduction_pct}%`})
                    </div>
                  </div>

                  <div className="card card-kpi">
                    <div style={{ fontSize: "11px", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>GOVERNANCE UTILITY (U)</div>
                    <div className="mono" style={{ fontSize: "21px", fontWeight: 700, marginTop: "4px" }}>
                      {formatNum(base.utility?.utility)} →{" "}
                      <span style={{ color: mit.utility?.utility >= 0 ? "var(--accent)" : "#fb7185" }}>{formatNum(mit.utility?.utility)}</span>
                    </div>
                    <div className="mono" style={{ fontSize: "11.5px", color: "var(--text-secondary)", marginTop: "6px" }}>
                      γ = {base.utility?.gamma} · Affected = {(sim.user_context_applied?.exposure_count || 1000).toLocaleString()}
                    </div>
                  </div>

                  <div className="card card-kpi">
                    <div style={{ fontSize: "11px", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>ESCALATION PROBABILITY</div>
                    <div className="mono" style={{ fontSize: "21px", fontWeight: 700, marginTop: "4px", color: esc?.percentage >= 50 ? "#fb7185" : "#fbbf24" }}>
                      {esc?.percentage ?? formatNum((base.ml?.escalation_probability || 0) * 100, 1)}%
                    </div>
                    <div style={{ fontSize: "11.5px", color: "var(--text-secondary)", marginTop: "6px" }}>
                      {esc?.risk_band || "P(S_k >= 0.60)"}
                    </div>
                  </div>
                </div>

                <div className="card">
                  <div className="section-title">
                    <span>CHRONICLE Governance Brief</span>
                    <span className="badge badge-blue">{auditData.agent_3_arbiter?.appeal_status}</span>
                  </div>
                  <div style={{ fontSize: "16px", fontWeight: 700, marginBottom: "6px", fontFamily: "var(--font-display)" }}>
                    {exp?.headline || `${base.clearance?.display} → ${mit.clearance?.display}`}
                  </div>
                  <p style={{ color: "var(--text-secondary)", marginBottom: "12px" }}>{exp?.verdict_summary || auditData.context_summary}</p>

                  <div className="grid-2">
                    <div className="card-elevated">
                      <div style={{ fontSize: "12px", fontWeight: 600, color: "#fb7185", marginBottom: "5px" }}>
                        Current Harms & Root Causes
                      </div>
                      <p style={{ fontSize: "13px", color: "var(--text-secondary)" }}>
                        {exp?.harm_analysis || "Compounded via Quadratic Power Mean (q=2) and Noisy-OR across extracted rubric dimensions."}
                      </p>
                    </div>

                    <div className="card-elevated">
                      <div style={{ fontSize: "12px", fontWeight: 600, color: "#34d399", marginBottom: "5px" }}>
                        Multi-Dimensional Benefits (Beyond Speed)
                      </div>
                      <p style={{ fontSize: "13px", color: "var(--text-secondary)" }}>
                        {exp?.benefit_analysis || `Normalized operational benefit B_norm = ${base.utility?.benefit_norm} across efficiency, consistency, and throughput.`}
                      </p>
                    </div>
                  </div>
                </div>

                <div className="grid-2">
                  <div className="card">
                    <div className="section-title">
                      <span>Future Probable Harms Forecast</span>
                      <span className="badge badge-amber">Downstream Watch</span>
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                      {(exp?.future_probable_harms || []).map((fh, i) => (
                        <div key={i} className="card-elevated">
                          <div style={{ fontWeight: 600, fontSize: "13px", color: "var(--text-primary)" }}>{fh.risk_title}</div>
                          <div style={{ fontSize: "12.5px", color: "var(--text-secondary)", marginTop: "3px" }}>{fh.mechanism}</div>
                          <div className="mono" style={{ fontSize: "11px", color: "var(--accent-amber)", marginTop: "5px" }}>
                            Early Signal: {fh.early_warning_signal}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="card">
                    <div className="section-title">
                      <span>Escalation Logit Drivers & Fastest Lever</span>
                      <span className="mono" style={{ fontSize: "11px" }}>P(S ≥ 0.60)</span>
                    </div>
                    <p style={{ fontSize: "12.5px", color: "var(--text-secondary)", marginBottom: "10px" }}>{exp?.escalation_interpretation}</p>

                    {esc?.top_escalating_drivers?.length > 0 && (
                      <div style={{ marginBottom: "10px" }}>
                        <div style={{ fontSize: "11px", fontFamily: "var(--font-mono)", color: "var(--text-muted)", marginBottom: "4px" }}>
                          TOP RISK-INCREASING FEATURES
                        </div>
                        <div style={{ display: "flex", flexWrap: "wrap", gap: "6px" }}>
                          {esc.top_escalating_drivers.map((d, idx) => (
                            <span key={idx} className="badge badge-rose">
                              {d.feature} (+{d.log_odds_impact})
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    {esc?.fastest_single_knob_fix && (
                      <div className="card-elevated" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "10px", marginTop: "10px" }}>
                        <div>
                          <div style={{ fontSize: "12px", fontWeight: 600 }}>{esc.fastest_single_knob_fix.label}</div>
                          <div className="mono" style={{ fontSize: "11px", color: "#34d399" }}>
                            Drops escalation risk by -{esc.fastest_single_knob_fix.probability_drop_pct}% →{" "}
                            {(esc.fastest_single_knob_fix.new_probability * 100).toFixed(1)}%
                          </div>
                        </div>
                        <button className="btn btn-sm btn-primary" onClick={applyFastestEscalationFix}>
                          Apply Fix →
                        </button>
                      </div>
                    )}
                  </div>
                </div>

                <div className="card">
                  <div className="section-title">
                    <span>Global Governance Harness Action Plan (EU AI Act · NIST · ISO 42001 · OWASP · India MeitY)</span>
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Control</th>
                        <th>Parameter Move</th>
                        <th>Global Harness Clause</th>
                        <th>Governance Rationale</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(auditData.agent_2_auditor?.mitigations || []).map((m, i) => (
                        <tr key={i}>
                          <td style={{ fontWeight: 600 }}>{m.control}</td>
                          <td className="mono" style={{ color: "var(--accent)" }}>
                            {m.knob_changed} → {m.target_value}
                          </td>
                          <td>
                            <span className="badge badge-blue">{m.harness_reference || "NIST AI RMF / ISO 42001"}</span>
                          </td>
                          <td style={{ color: "var(--text-secondary)" }}>{m.rationale}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}

            {/* ==============================================================
                PAGE 03: COUNTERFACTUAL LAB
               ============================================================== */}
            {activePage === "lab" && auditData && sim && labKnobs && (
              <>
                {diffLog && diffLog.knobs && (
                  <div key={flashKey} className="card flash-updated" style={{ borderColor: "color-mix(in srgb, var(--accent) 50%, transparent)", background: "color-mix(in srgb, var(--accent) 6%, var(--bg-panel))" }}>
                    <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: "8px", marginBottom: "6px" }}>
                      <strong style={{ color: "var(--accent)", fontSize: "13px" }}>WHAT CHANGED · COUNTERFACTUAL DELTA DIFF</strong>
                      <span className={`badge ${delta.pareto_improved ? "badge-emerald" : "badge-amber"}`}>
                        {delta.pareto_improved ? "PARETO IMPROVED (ΔH < 0, ΔU > 0)" : `EFFICIENCY RATIO: ${delta.mitigation_efficiency_ratio}`}
                      </span>
                    </div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: "6px", marginBottom: "8px" }}>
                      {diffLog.knobs.map((item, idx) => (
                        <span key={idx} className="badge badge-blue">
                          {item}
                        </span>
                      ))}
                    </div>
                    <div className="mono" style={{ fontSize: "12px", color: "var(--text-primary)" }}>
                      H_eff: {diffLog.hShift} &nbsp;|&nbsp; Utility U: {diffLog.uShift}
                    </div>
                    <div style={{ fontSize: "12.5px", color: "var(--text-secondary)", marginTop: "4px" }}>{diffLog.reason}</div>
                  </div>
                )}

                <div className="grid-2">
                  <div className="card">
                    <div className="section-title">
                      <span>Engineering & Governance Controls</span>
                      <button className="btn btn-sm btn-primary" onClick={() => runCustomSimulation()} disabled={simulating}>
                        {simulating ? "Simulating..." : "Re-Simulate Counterfactual"}
                      </button>
                    </div>

                    <div style={{ marginBottom: "14px" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "12.5px", marginBottom: "6px" }}>
                        <span>AI-Only Work Allocation</span>
                        <span className="mono" style={{ color: "var(--accent)" }}>
                          {labKnobs.AI_Only_Work_Percentage}% AI / {labKnobs.Collaborative_Work_Percentage}% Collab / {labKnobs.Human_Only_Work_Percentage}% Human
                        </span>
                      </div>
                      <input
                        type="range"
                        min={5}
                        max={95}
                        step={5}
                        value={labKnobs.AI_Only_Work_Percentage ?? 50}
                        onChange={(e) => {
                          const ai = Number(e.target.value);
                          const rem = 100 - ai;
                          setLabKnobs((prev) => ({
                            ...prev,
                            AI_Only_Work_Percentage: ai,
                            Collaborative_Work_Percentage: Math.round(rem * 0.65),
                            Human_Only_Work_Percentage: rem - Math.round(rem * 0.65),
                            Actual_Replacement_Percentage: Math.min(ai, prev.Actual_Replacement_Percentage ?? Math.round(ai * 0.5)),
                          }));
                        }}
                        style={{ width: "100%" }}
                      />
                    </div>

                    <div className="grid-2">
                      {Object.entries(KNOB_OPTIONS).map(([knobKey, options]) => (
                        <div key={knobKey}>
                          <label style={{ display: "block", fontSize: "11.5px", color: "var(--text-secondary)", marginBottom: "4px" }}>
                            {knobKey.replace(/_/g, " ")}
                          </label>
                          <select
                            className="select mono"
                            style={{ fontSize: "12px", padding: "6px 8px" }}
                            value={labKnobs[knobKey] || options[0]}
                            onChange={(e) => setLabKnobs((prev) => ({ ...prev, [knobKey]: e.target.value }))}
                          >
                            {options.map((opt) => (
                              <option key={opt} value={opt}>
                                {opt}
                              </option>
                            ))}
                          </select>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
                    <div className="card">
                      <div className="section-title">
                        <span>±1-Level Sensitivity Bounds</span>
                        <span className="mono" style={{ fontSize: "11px" }}>Assumption Envelope</span>
                      </div>
                      {sim.sensitivity_band ? (
                        <div className="grid-3">
                          <div className="card-elevated">
                            <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>BEST CASE (-1 LVL)</div>
                            <div className="mono" style={{ fontSize: "15px", fontWeight: 700, color: "#34d399", marginTop: "4px" }}>
                              H = {formatNum(sim.sensitivity_band.h_eff?.low)}
                            </div>
                            <div className="mono" style={{ fontSize: "12px" }}>U = {formatNum(sim.sensitivity_band.utility?.high)}</div>
                            <div style={{ fontSize: "11px", marginTop: "4px" }}>{sim.sensitivity_band.clearance?.best_case}</div>
                          </div>

                          <div className="card-elevated" style={{ borderColor: "var(--accent)" }}>
                            <div style={{ fontSize: "11px", color: "var(--accent)" }}>POINT ESTIMATE</div>
                            <div className="mono" style={{ fontSize: "15px", fontWeight: 700, marginTop: "4px" }}>
                              H = {formatNum(sim.sensitivity_band.h_eff?.base)}
                            </div>
                            <div className="mono" style={{ fontSize: "12px" }}>U = {formatNum(sim.sensitivity_band.utility?.base)}</div>
                            <div style={{ fontSize: "11px", marginTop: "4px" }}>{sim.sensitivity_band.clearance?.base}</div>
                          </div>

                          <div className="card-elevated">
                            <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>WORST CASE (+1 LVL)</div>
                            <div className="mono" style={{ fontSize: "15px", fontWeight: 700, color: "#fbbf24", marginTop: "4px" }}>
                              H = {formatNum(sim.sensitivity_band.h_eff?.high)}
                            </div>
                            <div className="mono" style={{ fontSize: "12px" }}>U = {formatNum(sim.sensitivity_band.utility?.low)}</div>
                            <div style={{ fontSize: "11px", marginTop: "4px" }}>{sim.sensitivity_band.clearance?.worst_case}</div>
                          </div>
                        </div>
                      ) : (
                        <div style={{ color: "var(--text-secondary)" }}>Sensitivity band unavailable.</div>
                      )}
                    </div>

                    <div className="card">
                      <div className="section-title">
                        <span>Harm Rubric & ML Scaling Trace</span>
                      </div>
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Harm Category</th>
                            <th>Base S_k</th>
                            <th>Rule S_k</th>
                            <th>ML Factor</th>
                            <th>Final S_k</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(mit.harm_trace || []).map((ht, idx) => (
                            <tr key={idx}>
                              <td className="mono" style={{ fontSize: "11.5px" }}>{ht.harm_category}</td>
                              <td className="mono">{formatNum(ht.baseline_severity, 3)}</td>
                              <td className="mono">{formatNum(ht.rule_adjusted_severity, 3)}</td>
                              <td className="mono" style={{ color: "var(--accent)" }}>{ht.ml_scaling_factor}x</td>
                              <td className="mono" style={{ fontWeight: 700, color: "#34d399" }}>{formatNum(ht.final_severity, 3)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              </>
            )}

            {/* ==============================================================
                PAGE 04: 3D RISK TOPOLOGY
               ============================================================== */}
            {activePage === "topology" && auditData && (
              <div className="grid-2">
                <div className="card">
                  <div className="section-title">
                    <span>3D Counterfactual Risk-Utility Surface</span>
                    <div style={{ display: "flex", gap: "6px" }}>
                      <button className={`btn btn-sm ${surfaceMode === "utility" ? "btn-primary" : ""}`} onClick={() => setSurfaceMode("utility")}>
                        Utility Surface (U)
                      </button>
                      <button className={`btn btn-sm ${surfaceMode === "harm" ? "btn-primary" : ""}`} onClick={() => setSurfaceMode("harm")}>
                        Harm Surface (H_eff)
                      </button>
                    </div>
                  </div>

                  {loadingSurface ? (
                    <div style={{ height: "390px", display: "grid", placeItems: "center", color: "var(--text-secondary)" }}>
                      Computing 24 counterfactual surface grid points...
                    </div>
                  ) : surfaceData ? (
                    <Surface3DCanvas surfaceData={surfaceData} mode={surfaceMode} />
                  ) : (
                    <button className="btn btn-primary" onClick={load3DSurface}>
                      Generate 3D Surface Mesh
                    </button>
                  )}
                </div>

                <div className="card">
                  <div className="section-title">
                    <span>CHRONICLE Topology Interpretation</span>
                  </div>
                  {graphExplanation ? (
                    <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                      <div className="card-elevated">
                        <div style={{ fontSize: "11.5px", fontWeight: 600, color: "var(--accent)" }}>WHAT THE MESH REPRESENTS</div>
                        <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginTop: "4px" }}>{graphExplanation.what_mesh_represents}</p>
                      </div>
                      <div className="card-elevated">
                        <div style={{ fontSize: "11.5px", fontWeight: 600, color: "#fb7185" }}>WHY UTILITY DROPS / HARM SPIKES</div>
                        <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginTop: "4px" }}>{graphExplanation.why_downhill}</p>
                      </div>
                      <div className="card-elevated">
                        <div style={{ fontSize: "11.5px", fontWeight: 600, color: "#34d399" }}>PEAK UTILITY RIDGE</div>
                        <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginTop: "4px" }}>{graphExplanation.why_uphill}</p>
                      </div>
                      <div className="card-elevated">
                        <div style={{ fontSize: "11.5px", fontWeight: 600, color: "var(--accent-amber)" }}>OPTIMAL PARAMETER MOVE</div>
                        <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginTop: "4px" }}>{graphExplanation.how_to_improve}</p>
                      </div>
                    </div>
                  ) : (
                    <div style={{ color: "var(--text-secondary)" }}>Interpreting surface coordinates...</div>
                  )}
                </div>
              </div>
            )}

            {/* ==============================================================
                PAGE 05: BENCHMARKS & LIVE MATH TELEMETRY
               ============================================================== */}
            {activePage === "telemetry" && (
              <>
                <div className="card">
                  <div className="section-title">
                    <span>Live Math Telemetry Console (Zero-LLM-Math Audit Trail)</span>
                    <span className="badge badge-emerald">{sim?.math_version || "v2.2-full"}</span>
                  </div>
                  {!mathTel ? (
                    <div style={{ color: "var(--text-secondary)" }}>
                      Run an audit from <strong>01 · Audit Intake</strong> to inspect live substituted equations for your scenario.
                    </div>
                  ) : (
                    <div className="grid-2">
                      {Object.entries(mathTel).map(([stepKey, details]) => (
                        <div key={stepKey} className="card-elevated">
                          <div className="mono" style={{ fontSize: "11.5px", fontWeight: 700, color: "var(--accent)", marginBottom: "5px" }}>
                            {stepKey.replace(/_/g, " ").toUpperCase()}
                          </div>
                          <div className="mono" style={{ fontSize: "12px", color: "var(--text-primary)", background: "var(--bg-root)", padding: "7px 9px", borderRadius: "4px", marginBottom: "8px", borderLeft: "2px solid var(--accent)" }}>
                            {details.formula}
                          </div>
                          <Rows data={Object.fromEntries(Object.entries(details).filter(([k]) => k !== "formula"))} />
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="card">
                  <div className="section-title">
                    <span>Trained 4-Family ML Ensemble Benchmarks</span>
                    <span className="mono" style={{ fontSize: "11px" }}>
                      {typeof mlMetrics?.dataset_rows === "object" && mlMetrics?.dataset_rows !== null
                        ? `Deployments: ${mlMetrics.dataset_rows.deployments ?? "—"} · Harm Rows: ${mlMetrics.dataset_rows.harm_ml_rows ?? "—"} · Benefit Rows: ${mlMetrics.dataset_rows.benefit_ml_rows ?? "—"}`
                        : `Dataset: ${mlMetrics?.dataset_rows || "5-Table Relational Schema"}`}
                    </span>
                  </div>
                  {mlMetrics ? (
                    <div className="grid-2">
                      {Object.entries(mlMetrics.models || mlMetrics).map(([k, v]) => (
                        <div key={k} className="card-elevated">
                          <div className="mono" style={{ fontSize: "11.5px", fontWeight: 700, color: "var(--accent)", marginBottom: "6px" }}>
                            {k.replace(/_/g, " ").toUpperCase()}
                          </div>
                          {v && typeof v === "object" ? <Rows data={v} /> : <div className="mono">{String(v)}</div>}
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div style={{ color: "var(--text-secondary)" }}>Loading model metadata...</div>
                  )}
                </div>
              </>
            )}
          </div>
        </main>
      </div>

      {/* ====================================================================
          GLOBAL BOTTOM-RIGHT FLOATING "ASK CHRONICLE" POPUP
         ==================================================================== */}
      {chatOpen && (
        <div className="chronicle-drawer">
          <div style={{ padding: "10px 14px", borderBottom: "1px solid var(--border-subtle)", display: "flex", justifyContent: "space-between", alignItems: "center", background: "var(--bg-elevated)" }}>
            <div>
              <div style={{ fontWeight: 700, fontSize: "13px" }}>Ask CHRONICLE</div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                Context: Page {NAV_PAGES.find((p) => p.id === activePage)?.step} · {NAV_PAGES.find((p) => p.id === activePage)?.label}
              </div>
            </div>
            <button className="btn btn-sm" onClick={() => setChatOpen(false)}>
              ✕
            </button>
          </div>

          <div style={{ flex: 1, overflowY: "auto", padding: "12px", display: "flex", flexDirection: "column", gap: "10px" }}>
            {chatMessages.map((m, i) => (
              <div
                key={i}
                style={{
                  alignSelf: m.role === "user" ? "flex-end" : "flex-start",
                  maxWidth: "88%",
                  background: m.role === "user" ? "color-mix(in srgb, var(--accent) 32%, #091322)" : "var(--bg-elevated)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "8px",
                  padding: "8px 11px",
                  fontSize: "12.5px",
                }}
              >
                <div>{m.text}</div>
                {m.cited?.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "4px", marginTop: "6px" }}>
                    {m.cited.map((c, idx) => (
                      <span key={idx} className="badge badge-blue" style={{ fontSize: "10px" }}>
                        {c}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {chatLoading && <div style={{ fontSize: "12px", color: "var(--text-muted)" }}>Chronicle is checking telemetry...</div>}
          </div>

          <div style={{ padding: "8px 12px", borderTop: "1px solid var(--border-subtle)", display: "flex", flexWrap: "wrap", gap: "5px" }}>
            {pageSuggestions.map((s, idx) => (
              <button key={idx} className="btn btn-sm" style={{ fontSize: "11px", padding: "4px 8px" }} onClick={() => sendChatMessage(s)} disabled={chatLoading}>
                {s}
              </button>
            ))}
          </div>

          <div style={{ padding: "10px", borderTop: "1px solid var(--border-subtle)", display: "flex", gap: "6px" }}>
            <input
              type="text"
              className="input"
              style={{ padding: "7px 10px", fontSize: "12.5px" }}
              maxLength={500}
              placeholder="Ask about formulas, tiers, or harnesses..."
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && sendChatMessage()}
            />
            <button className="btn btn-primary btn-sm" onClick={() => sendChatMessage()} disabled={chatLoading || !chatInput.trim()}>
              Send
            </button>
          </div>
        </div>
      )}

      <button className="chronicle-fab" onClick={() => setChatOpen((o) => !o)}>
        <span style={{ color: "var(--accent)" }}>●</span>
        <span>{chatOpen ? "Close Chronicle" : "Ask Chronicle"}</span>
      </button>
    </div>
  );
}