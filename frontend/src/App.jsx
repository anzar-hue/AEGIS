import React, { useEffect, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

const THEME_PALETTE = {
  memo:   { hex: "#38BDF8", deep: "#2563EB", rgb: "56, 189, 248",  deepRgb: "37, 99, 235",  bolt: "186, 230, 253" },
  lab:    { hex: "#34D399", deep: "#059669", rgb: "52, 211, 153",  deepRgb: "5, 150, 105",  bolt: "167, 243, 208" },
  mesh:   { hex: "#FB7185", deep: "#E11D48", rgb: "251, 113, 133", deepRgb: "225, 29, 72",  bolt: "254, 205, 211" },
  verify: { hex: "#C084FC", deep: "#7C3AED", rgb: "192, 132, 252", deepRgb: "124, 58, 237", bolt: "233, 213, 255" },
};

function classifyClearanceTier(hEff, utility) {
  if (hEff >= 0.72 || utility < -0.1) return { label: "TIER 4 · BLOCKED", cls: "bg-red-500/15 text-red-400 border-red-500/40" };
  if (hEff >= 0.5 || utility < 0.05) return { label: "TIER 3 · HITL HOLD", cls: "bg-amber-500/15 text-amber-300 border-amber-500/40" };
  if (hEff >= 0.25) return { label: "TIER 2 · GUARDRAILED", cls: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40" };
  return { label: "TIER 1 · CLEARED", cls: "bg-sky-500/15 text-sky-300 border-sky-400/40" };
}

function AegisFavicon({ color }) {
  return (
    <svg width="32" height="32" viewBox="0 0 64 64" fill="none" className="shrink-0" style={{ filter: `drop-shadow(0 0 10px ${color}88)` }}>
      <path d="M32 6L54 15V31C54 45.2 44.6 54.8 32 59C19.4 54.8 10 45.2 10 31V15L32 6Z" fill="#070D1D" stroke={color} strokeWidth="3.5" />
      <path d="M32 15L45 21V31C45 40 39.4 46.6 32 49.5C24.6 46.6 19 40 19 31V21L32 15Z" stroke={color} strokeOpacity="0.45" strokeWidth="1.5" />
      <path d="M34 20L24 34H32L30 44L40 30H32L34 20Z" fill={color} />
    </svg>
  );
}

const NAV_ITEMS = [
  {
    id: "memo",
    num: "01",
    label: "ARENA AUDIT",
    icon: (
      <svg className="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <path d="M12 3l8 3v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6l8-3z" />
        <path d="M9.5 12l2 2 3.5-4" />
      </svg>
    ),
  },
  {
    id: "lab",
    num: "02",
    label: "COUNTERFACTUAL LAB",
    icon: (
      <svg className="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <path d="M4 7h16M4 17h16M9 7v0a2 2 0 100-0.01M15 17v0a2 2 0 100-0.01" strokeLinecap="round" />
        <circle cx="9" cy="7" r="2.2" fill="#020612" />
        <circle cx="15" cy="17" r="2.2" fill="#020612" />
      </svg>
    ),
  },
  {
    id: "mesh",
    num: "03",
    label: "3D TOPOLOGY MESH",
    icon: (
      <svg className="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <path d="M12 3l8.5 4.8v8.4L12 21l-8.5-4.8V7.8L12 3z" />
        <path d="M12 12l8.5-4.2M12 12v9M12 12L3.5 7.8" />
      </svg>
    ),
  },
  {
    id: "verify",
    num: "04",
    label: "MODEL BENCHMARKS",
    icon: (
      <svg className="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <path d="M4 19h16M7 16v-5M12 16V7M17 16v-8" strokeLinecap="round" />
      </svg>
    ),
  },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("memo");
  const [health, setHealth] = useState({ status: "connecting", llm_provider: "groq", model: "—" });
  const [presets, setPresets] = useState([]);
  const [metrics, setMetrics] = useState(null);

  const [scenarioText, setScenarioText] = useState("");
  const [loading, setLoading] = useState(false);
  const [activeStep, setActiveStep] = useState(-1);
  const [elapsedMs, setElapsedMs] = useState(null);
  const [analysis, setAnalysis] = useState(null);

  const [labKnobs, setLabKnobs] = useState({
    AI_Only_Work_Percentage: 35,
    Human_Oversight_Level: "HUMAN_IN_LOOP",
    Human_Appeal_Mechanism: "FULL",
    Fallback_Mechanism: "YES",
    Continuous_Monitoring: "YES",
    Transparency_Mechanism: "FULL",
  });
  const [includeSecondary, setIncludeSecondary] = useState(false);
  const [secHarmCat, setSecHarmCat] = useState("DENIAL_OF_APPEAL");
  const [secHarmStatus, setSecHarmStatus] = useState("CONFIRMED");
  const [secHarmRev, setSecHarmRev] = useState(3);
  const [labResult, setLabResult] = useState(null);
  const [labLoading, setLabLoading] = useState(false);

  const [surfaceData, setSurfaceData] = useState(null);
  const [plotMode, setPlotMode] = useState("utility");
  const [meshExplanation, setMeshExplanation] = useState(null);
  const [meshLoading, setMeshLoading] = useState(false);
  const [devOpen, setDevOpen] = useState(false);
  const [runHistory, setRunHistory] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("aegis_run_history") || "[]");
    } catch {
      return [];
    }
  });

  function loadFromHistory(item) {
    setScenarioText(item.scenarioText);
    setAnalysis(item.analysis);
    setSurfaceData(item.surfaceData);
    setElapsedMs(item.elapsedMs);
    setActiveStep(4);
    setLabResult(null);
    setMeshExplanation(null);
    const mk = item.analysis.agent_2_audit_mitigation.mitigated_knobs;
    setLabKnobs({
      AI_Only_Work_Percentage: mk.AI_Only_Work_Percentage || 35,
      Human_Oversight_Level: mk.Human_Oversight_Level || "HUMAN_IN_LOOP",
      Human_Appeal_Mechanism: mk.Human_Appeal_Mechanism || "FULL",
      Fallback_Mechanism: mk.Fallback_Mechanism || "YES",
      Continuous_Monitoring: mk.Continuous_Monitoring || "YES",
      Transparency_Mechanism: mk.Transparency_Mechanism || "FULL",
    });
  }

  const canvasRef = useRef(null);
  const dotRef = useRef(null);
  const ringRef = useRef(null);
  const themeRef = useRef(THEME_PALETTE.memo);

  const theme = THEME_PALETTE[activeTab];

  // Sync body data-theme + dynamic browser tab favicon
  useEffect(() => {
    document.body.setAttribute("data-theme", activeTab);
    themeRef.current = THEME_PALETTE[activeTab];
    const c = encodeURIComponent(THEME_PALETTE[activeTab].hex);
    const svgIcon = `data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cpath d='M32 6L54 15V31C54 45.2 44.6 54.8 32 59C19.4 54.8 10 45.2 10 31V15L32 6Z' fill='%23070D1D' stroke='${c}' stroke-width='4'/%3E%3Cpath d='M34 20L24 34H32L30 44L40 30H32L34 20Z' fill='${c}'/%3E%3C/svg%3E`;
    let link = document.querySelector("link[rel~='icon']");
    if (!link) {
      link = document.createElement("link");
      link.rel = "icon";
      document.head.appendChild(link);
    }
    link.href = svgIcon;
  }, [activeTab]);

  // 1. LIVE ELECTRIC CIRCUIT + LIGHTNING ARC CANVAS (Theme-Reactive)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    let w = (canvas.width = window.innerWidth);
    let h = (canvas.height = window.innerHeight);
    let rafId;

    const GRID = 52;
    let mouse = { x: w * 0.5, y: h * 0.35 };
    const pulses = Array.from({ length: 16 }, () => ({
      x: Math.floor(Math.random() * (w / GRID)) * GRID,
      y: Math.floor(Math.random() * (h / GRID)) * GRID,
      dx: Math.random() > 0.5 ? 1 : 0,
      dy: 0,
      speed: 2 + Math.random() * 2.5,
      trail: [],
    }));
    pulses.forEach((p) => {
      if (p.dx === 0) p.dy = Math.random() > 0.5 ? 1 : -1;
      else p.dx = Math.random() > 0.5 ? 1 : -1;
    });

    const bolts = [];
    const spawnBolt = (x1, y1, x2, y2) => {
      const pts = [{ x: x1, y: y1 }];
      const segs = 7;
      for (let i = 1; i < segs; i++) {
        const t = i / segs;
        pts.push({
          x: x1 + (x2 - x1) * t + (Math.random() - 0.5) * 34,
          y: y1 + (y2 - y1) * t + (Math.random() - 0.5) * 34,
        });
      }
      pts.push({ x: x2, y: y2 });
      bolts.push({ pts, life: 1.0 });
    };

    const onResize = () => {
      w = canvas.width = window.innerWidth;
      h = canvas.height = window.innerHeight;
    };
    const onMove = (e) => {
      mouse.x = e.clientX;
      mouse.y = e.clientY;
    };
    const onClick = (e) => {
      const gx = Math.round(e.clientX / GRID) * GRID;
      const gy = Math.round(e.clientY / GRID) * GRID;
      spawnBolt(e.clientX, e.clientY, gx + (Math.random() - 0.5) * 220, gy + (Math.random() - 0.5) * 220);
      spawnBolt(e.clientX, e.clientY, gx + (Math.random() - 0.5) * 180, gy + (Math.random() - 0.5) * 180);
    };

    window.addEventListener("resize", onResize);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mousedown", onClick);

    const draw = () => {
      const pal = themeRef.current;
      ctx.fillStyle = "#020612";
      ctx.fillRect(0, 0, w, h);

      const g1 = ctx.createRadialGradient(w * 0.78, h * 0.28, 10, w * 0.78, h * 0.28, w * 0.55);
      g1.addColorStop(0, `rgba(${pal.deepRgb}, 0.22)`);
      g1.addColorStop(0.5, `rgba(${pal.deepRgb}, 0.06)`);
      g1.addColorStop(1, "transparent");
      ctx.fillStyle = g1;
      ctx.fillRect(0, 0, w, h);

      const gMouse = ctx.createRadialGradient(mouse.x, mouse.y, 0, mouse.x, mouse.y, 260);
      gMouse.addColorStop(0, `rgba(${pal.rgb}, 0.14)`);
      gMouse.addColorStop(1, "transparent");
      ctx.fillStyle = gMouse;
      ctx.fillRect(0, 0, w, h);

      ctx.fillStyle = `rgba(${pal.rgb}, 0.18)`;
      for (let x = 0; x < w; x += GRID) {
        for (let y = 0; y < h; y += GRID) {
          ctx.fillRect(x - 1, y - 1, 2, 2);
        }
      }

      pulses.forEach((p) => {
        p.x += p.dx * p.speed;
        p.y += p.dy * p.speed;
        p.trail.push({ x: p.x, y: p.y });
        if (p.trail.length > 22) p.trail.shift();

        if (Math.abs(p.x % GRID) < p.speed && Math.abs(p.y % GRID) < p.speed && Math.random() < 0.14) {
          if (p.dx !== 0) {
            p.dx = 0;
            p.dy = Math.random() > 0.5 ? 1 : -1;
          } else {
            p.dy = 0;
            p.dx = Math.random() > 0.5 ? 1 : -1;
          }
        }
        if (p.x < 0 || p.x > w || p.y < 0 || p.y > h) {
          p.x = Math.floor(Math.random() * (w / GRID)) * GRID;
          p.y = Math.floor(Math.random() * (h / GRID)) * GRID;
          p.trail = [];
        }

        if (p.trail.length > 1) {
          ctx.beginPath();
          ctx.moveTo(p.trail[0].x, p.trail[0].y);
          for (let i = 1; i < p.trail.length; i++) ctx.lineTo(p.trail[i].x, p.trail[i].y);
          ctx.strokeStyle = `rgba(${pal.rgb}, 0.55)`;
          ctx.lineWidth = 1.4;
          ctx.shadowColor = pal.hex;
          ctx.shadowBlur = 10;
          ctx.stroke();
          ctx.shadowBlur = 0;
        }
      });

      if (Math.random() < 0.015) {
        const sx = Math.floor(Math.random() * (w / GRID)) * GRID;
        const sy = Math.floor(Math.random() * (h / GRID)) * GRID;
        spawnBolt(sx, sy, sx + (Math.random() - 0.5) * 260, sy + (Math.random() - 0.5) * 180);
      }

      for (let i = bolts.length - 1; i >= 0; i--) {
        const b = bolts[i];
        ctx.beginPath();
        ctx.moveTo(b.pts[0].x, b.pts[0].y);
        for (let j = 1; j < b.pts.length; j++) ctx.lineTo(b.pts[j].x, b.pts[j].y);
        ctx.strokeStyle = `rgba(${pal.bolt}, ${b.life})`;
        ctx.lineWidth = 1.8;
        ctx.shadowColor = pal.hex;
        ctx.shadowBlur = 18;
        ctx.stroke();
        ctx.shadowBlur = 0;
        b.life -= 0.06;
        if (b.life <= 0) bolts.splice(i, 1);
      }

      rafId = requestAnimationFrame(draw);
    };
    draw();

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mousedown", onClick);
    };
  }, []);

  // 2. ELECTRIC CROSSHAIR CURSOR (Fixed full-width fit on all buttons)
  useEffect(() => {
    let mx = window.innerWidth / 2, my = window.innerHeight / 2;
    let rx = mx, ry = my, rafId;
    let lockedEl = null;

    const onMove = (e) => {
      mx = e.clientX;
      my = e.clientY;
      if (dotRef.current) {
        dotRef.current.style.left = `${mx}px`;
        dotRef.current.style.top = `${my}px`;
      }
      // Lock onto buttons/selects/chips cleanly, but stay free inside large textareas
      lockedEl = e.target.closest("button, select, .lock-target");
      ringRef.current?.classList.toggle("locked", Boolean(lockedEl));
    };

    const loop = () => {
      let tx = mx, ty = my, tw = 30, th = 30;
      if (lockedEl) {
        const r = lockedEl.getBoundingClientRect();
        tx = r.left + r.width / 2;
        ty = r.top + r.height / 2;
        tw = r.width + 8;
        th = r.height + 8;
      }
      rx += (tx - rx) * 0.24;
      ry += (ty - ry) * 0.24;
      if (ringRef.current) {
        ringRef.current.style.left = `${rx}px`;
        ringRef.current.style.top = `${ry}px`;
        ringRef.current.style.width = `${tw}px`;
        ringRef.current.style.height = `${th}px`;
      }
      rafId = requestAnimationFrame(loop);
    };
    window.addEventListener("mousemove", onMove);
    loop();
    return () => {
      window.removeEventListener("mousemove", onMove);
      cancelAnimationFrame(rafId);
    };
  }, []);

  // 3. API BOOTSTRAP + TAB SHORTCUT
  useEffect(() => {
    (async () => {
      try {
        setHealth(await (await fetch(`${API_BASE}/api/health`)).json());
        const p = await (await fetch(`${API_BASE}/api/presets`)).json();
        setPresets(p.presets || []);
        setMetrics(await (await fetch(`${API_BASE}/api/model-metrics`)).json());
      } catch {
        setHealth({ status: "offline", llm_provider: "offline", model: "—" });
      }
    })();
    const onKey = (e) => {
      const t = document.activeElement?.tagName || "";
      if (e.key === "Tab" && !["INPUT", "TEXTAREA", "SELECT"].includes(t)) {
        e.preventDefault();
        setDevOpen((v) => !v);
      } else if (e.key === "Escape") setDevOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // 4. PLOTLY 3D SURFACE
  useEffect(() => {
    if (activeTab !== "mesh" || !surfaceData || !window.Plotly) return;
    const isU = plotMode === "utility";
    const trace = {
      type: "surface",
      x: surfaceData.x_vals,
      y: surfaceData.y_labels,
      z: isU ? surfaceData.z_utility : surfaceData.z_harm,
      colorscale: isU ? [[0, "#E11D48"], [0.5, "#FB7185"], [1, "#10B981"]] : [[0, "#10B981"], [0.5, "#F59E0B"], [1, "#E11D48"]],
      opacity: 0.94,
      contours: { z: { show: true, usecolormap: true, project: { z: true } } },
    };
    const layout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      margin: { l: 0, r: 0, b: 0, t: 10 },
      scene: {
        xaxis: { title: "AI-Only Work %", color: "#94A3B8", gridcolor: "#4C0519" },
        yaxis: { title: "Oversight Tier", color: "#94A3B8", gridcolor: "#4C0519" },
        zaxis: { title: isU ? "Utility (U)" : "Harm (H_eff)", color: "#FB7185", gridcolor: "#4C0519" },
        bgcolor: "rgba(0,0,0,0)",
      },
      font: { family: "JetBrains Mono, monospace", size: 10, color: "#E2E8F0" },
    };
    setTimeout(() => window.Plotly.newPlot("plotly-3d-container", [trace], layout, { responsive: true, displayModeBar: false }), 80);
  }, [activeTab, surfaceData, plotMode]);

  async function runFullAnalysis() {
    if (!scenarioText.trim()) return alert("Select a scenario preset or type one.");
    setLoading(true);
    setActiveStep(0);
    const timer = setInterval(() => setActiveStep((s) => (s + 1) % 5), 900);
    const t0 = performance.now();
    try {
      const res = await fetch(`${API_BASE}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario_text: scenarioText }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setElapsedMs(Math.round(performance.now() - t0));
      setAnalysis(data);
      setActiveStep(4);
      const mk = data.agent_2_audit_mitigation.mitigated_knobs;
      setLabKnobs({
        AI_Only_Work_Percentage: mk.AI_Only_Work_Percentage || 35,
        Human_Oversight_Level: mk.Human_Oversight_Level || "HUMAN_IN_LOOP",
        Human_Appeal_Mechanism: mk.Human_Appeal_Mechanism || "FULL",
        Fallback_Mechanism: mk.Fallback_Mechanism || "YES",
        Continuous_Monitoring: mk.Continuous_Monitoring || "YES",
        Transparency_Mechanism: mk.Transparency_Mechanism || "FULL",
      });
      const sRes = await fetch(`${API_BASE}/api/surface-3d`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario_title: data.agent_1_extraction.scenario_title,
          baseline_knobs: data.agent_1_extraction.deployment_knobs,
          mitigated_knobs: mk,
          baseline_harms: data.agent_1_extraction.harms,
          benefit_category: data.agent_1_extraction.benefit_category,
        }),
      });
      const sData = await sRes.json();
      const ms = Math.round(performance.now() - t0);
      setElapsedMs(ms);
      setSurfaceData(sData);
      setMeshExplanation(null);

      const newEntry = {
        id: Date.now(),
        title: data.agent_1_extraction.scenario_title || "Governance Audit",
        scenarioText,
        analysis: data,
        surfaceData: sData,
        elapsedMs: ms,
      };
      setRunHistory((prev) => {
        const updated = [newEntry, ...prev.filter((x) => x.title !== newEntry.title)].slice(0, 4);
        try {
          localStorage.setItem("aegis_run_history", JSON.stringify(updated));
        } catch {}
        return updated;
      });
    } catch (err) {
      alert("Analysis failed: " + err.message);
      setActiveStep(-1);
    } finally {
      clearInterval(timer);
      setLoading(false);
    }
  }

  async function resolveAppeal(decision) {
    if (!analysis?.agent_3_appeal) return;
    const a1 = analysis.agent_1_extraction, a2 = analysis.agent_2_audit_mitigation, a3 = analysis.agent_3_appeal;
    const res = await fetch(`${API_BASE}/api/approve-appeal`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision,
        scenario_title: a1.scenario_title,
        context_summary: a1.context_summary,
        baseline_knobs: a1.deployment_knobs,
        mitigated_knobs: a2.mitigated_knobs,
        original_harms: a1.harms,
        proposed_override_harms: a3.proposed_override_harms,
        benefit_category: a1.benefit_category,
        mitigations: a2.mitigations,
      }),
    });
    const updated = await res.json();
    setAnalysis({ ...analysis, simulation: updated.simulation, agent_4_explanation: updated.agent_4_explanation, agent_3_appeal: { ...a3, appeal_required: false } });
  }

  async function runCustomSimulation() {
    if (!analysis) return;
    setLabLoading(true);
    const a1 = analysis.agent_1_extraction;
    const aiPct = Number(labKnobs.AI_Only_Work_Percentage);
    const rem = 100 - aiPct;
    const customKnobs = { ...a1.deployment_knobs, ...labKnobs, AI_Only_Work_Percentage: aiPct, Human_Only_Work_Percentage: rem * 0.5, Collaborative_Work_Percentage: rem * 0.5, Actual_Replacement_Percentage: Math.round(aiPct * 0.6) };
    let customHarms = null;
    if (includeSecondary) {
      customHarms = [...a1.harms, { harm_category: secHarmCat, harm_dimension: "SOVEREIGNTY", confirmation_status: secHarmStatus, levels: { Nature: 3, Magnitude: 3, Scope: 2, Duration: 3, Reversibility: Number(secHarmRev) || 3 } }];
    }
    const res = await fetch(`${API_BASE}/api/simulate-custom`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario_title: a1.scenario_title, context_summary: a1.context_summary, baseline_knobs: a1.deployment_knobs, mitigated_knobs: customKnobs, baseline_harms: a1.harms, mitigated_harms: customHarms, benefit_category: a1.benefit_category, run_explainer: true }),
    });
    setLabResult(await res.json());
    setLabLoading(false);
  }

  async function explainCurrentMesh() {
    if (!surfaceData || !analysis) return;
    setMeshLoading(true);
    const res = await fetch(`${API_BASE}/api/explain-graph`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario_title: analysis.agent_1_extraction.scenario_title, surface_data: surfaceData }),
    });
    setMeshExplanation(await res.json());
    setMeshLoading(false);
  }

  const sim = analysis?.simulation;
  const tBefore = sim ? classifyClearanceTier(sim.baseline.rubric_h_eff, sim.baseline.utility.utility) : null;
  const tAfter = sim ? classifyClearanceTier(sim.mitigated.rubric_h_eff, sim.mitigated.utility.utility) : null;

  return (
    <div className="min-h-screen relative flex">
      <canvas ref={canvasRef} className="fixed inset-0 -z-10 pointer-events-none" />
      <div id="cursor-dot" ref={dotRef} />
      <div id="cursor-ring" ref={ringRef} />

      {/* LEFT VERTICAL COMMAND RAIL */}
      <aside
        className="sticky top-0 h-screen w-20 lg:w-64 shrink-0 bg-[#030712]/88 backdrop-blur-xl flex flex-col justify-between p-4 z-30 transition-colors duration-500 overflow-y-auto"
        style={{ borderRight: `1px solid rgba(${theme.rgb}, 0.22)` }}
      >
        <div className="space-y-8">
          <div className="flex items-center gap-3 px-1 pt-1">
            <AegisFavicon color={theme.hex} />
            <div className="hidden lg:block leading-tight">
              <span className="font-display font-bold tracking-wider text-base text-white block">AEGIS-HIA</span>
              <span className="text-[10px] font-mono theme-text tracking-widest">AGENTICX 2.0</span>
            </div>
          </div>

          <nav className="space-y-1.5">
            {NAV_ITEMS.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className="w-full relative flex items-center gap-3 px-3.5 py-3 text-left font-mono text-xs rounded-md transition-all"
                  style={{
                    backgroundColor: isActive ? `rgba(${theme.deepRgb}, 0.24)` : "transparent",
                    border: isActive ? `1px solid rgba(${theme.rgb}, 0.55)` : "1px solid transparent",
                    color: isActive ? "#FFFFFF" : "#94A3B8",
                    boxShadow: isActive ? `0 0 20px rgba(${theme.deepRgb}, 0.25)` : "none",
                  }}
                >
                  {isActive && (
                    <span
                      className="absolute left-0 top-1.5 bottom-1.5 w-1 rounded-r"
                      style={{ backgroundColor: theme.hex, boxShadow: `0 0 10px ${theme.hex}` }}
                    />
                  )}
                  <span style={{ color: isActive ? theme.hex : "#64748B" }}>{item.icon}</span>
                  <span className="hidden lg:inline tracking-wide">{item.label}</span>
                </button>
              );
            })}
          </nav>
          {/* ACTIVE AUDIT HUD */}
          <div
            className="hidden lg:block p-3.5 rounded-md space-y-2.5 font-mono transition-colors duration-500"
            style={{
              backgroundColor: `rgba(${theme.deepRgb}, 0.12)`,
              border: `1px solid rgba(${theme.rgb}, 0.25)`,
            }}
          >
            <div className="flex items-center justify-between text-[10px]">
              <span className="theme-text tracking-widest">ACTIVE AUDIT</span>
              <span className="text-slate-500">{sim ? "LIVE" : "IDLE"}</span>
            </div>
            {analysis && sim ? (
              <div className="space-y-2">
                <p className="text-xs text-white font-sans font-semibold leading-snug line-clamp-2">
                  {analysis.agent_1_extraction.scenario_title}
                </p>
                <div className="flex items-center justify-between text-[10px] pt-1 border-t border-white/10">
                  <span className="text-slate-400">H_eff</span>
                  <span className="text-white font-bold">{sim.mitigated.rubric_h_eff.toFixed(3)}</span>
                </div>
                <div className="flex items-center justify-between text-[10px]">
                  <span className="text-slate-400">Utility U</span>
                  <span className="theme-text font-bold">{sim.mitigated.utility.utility.toFixed(3)}</span>
                </div>
                <div className={`text-[10px] text-center py-1 border ${tAfter.cls}`}>
                  {tAfter.label}
                </div>
              </div>
            ) : (
              <p className="text-[11px] font-sans text-slate-500 leading-relaxed">
                No audit loaded. Launch a scenario in Tab 01 to populate live telemetry.
              </p>
            )}
          </div>

          {/* SESSION RUN HISTORY (0 ms Instant Reload) */}
          <div className="hidden lg:block space-y-2">
            <div className="flex items-center justify-between px-1 font-mono text-[10px]">
              <span className="text-slate-400 tracking-widest">SESSION RUNS</span>
              {runHistory.length > 0 && (
                <button
                  onClick={() => {
                    setRunHistory([]);
                    localStorage.removeItem("aegis_run_history");
                  }}
                  className="text-slate-500 hover:text-slate-300"
                >
                  CLEAR
                </button>
              )}
            </div>
            {runHistory.length > 0 ? (
              <div className="space-y-1.5">
                {runHistory.map((item) => {
                  const isCurrent = analysis?.agent_1_extraction?.scenario_title === item.title;
                  return (
                    <button
                      key={item.id}
                      onClick={() => loadFromHistory(item)}
                      className="w-full text-left p-2.5 rounded-md transition-all font-mono"
                      style={{
                        backgroundColor: isCurrent ? `rgba(${theme.deepRgb}, 0.22)` : "rgba(0,0,0,0.35)",
                        border: isCurrent ? `1px solid rgba(${theme.rgb}, 0.5)` : "1px solid rgba(255,255,255,0.07)",
                      }}
                    >
                      <div className="text-[11px] text-slate-200 font-sans truncate">{item.title}</div>
                      <div className="flex justify-between text-[9px] text-slate-500 mt-1">
                        <span>H: {item.analysis.simulation.mitigated.rubric_h_eff.toFixed(2)}</span>
                        <span className="theme-text">U: {item.analysis.simulation.mitigated.utility.utility.toFixed(2)}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="p-3 rounded-md bg-black/30 border border-white/5 text-[11px] text-slate-500 font-sans">
                Completed audits appear here for instant 0 ms reload during demos.
              </div>
            )}
          </div>
        </div>

        <div className="space-y-3">
          <button
            onClick={() => setDevOpen(true)}
            className="w-full py-2.5 px-3 rounded-md text-[11px] font-mono flex items-center justify-between transition-all hud-chip theme-text"
          >
            <span className="hidden lg:inline">DEV INSPECTOR</span>
            <kbd className="px-1.5 py-0.5 bg-black/60 border border-white/15 rounded text-[9px] text-slate-300">TAB</kbd>
          </button>
          <div className="flex items-center gap-2 text-[10px] font-mono text-slate-400 px-1">
            <span
              className="w-2 h-2 rounded-full shrink-0"
              style={{
                backgroundColor: health.status === "ok" ? theme.hex : "#EF4444",
                boxShadow: health.status === "ok" ? `0 0 10px ${theme.hex}` : "none",
              }}
            />
            <span className="hidden lg:inline truncate">{health.status === "ok" ? `GROQ · ${health.model}` : "OFFLINE"}</span>
          </div>
        </div>
      </aside>

      {/* MAIN ARENA STAGE */}
      <main className="flex-1 min-w-0 p-6 lg:p-10 space-y-8 max-w-6xl mx-auto">
        <section
          className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-6 transition-colors duration-500"
          style={{ borderBottom: `1px solid rgba(${theme.rgb}, 0.22)` }}
        >
          <div className="space-y-3">
            <div className="arena-ribbon inline-block px-4 py-1 text-[11px] font-mono tracking-widest uppercase">
              FTS '26 · AI & ROBOTICS HACKATHON · TEAM TEMPEST
            </div>
            <h1 className="font-display text-4xl lg:text-5xl font-bold tracking-tight leading-none">
              AEGIS-HIA <span className="arena-gradient-text">2.0 ARENA</span>
            </h1>
            <p className="text-xs lg:text-sm text-slate-400 max-w-2xl">
              Deterministic Zero-LLM-Math governance engine powered by 4 autonomous agents and a 4-model ML ensemble. Click anywhere on the background to discharge an electric arc.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-2 font-mono text-[10px]">
            {["SENTINEL", "AEGIS-AUDITOR", "ARBITER", "CHRONICLE"].map((ag, i) => (
              <div
                key={ag}
                className="px-3 py-1.5 border transition-all"
                style={{
                  borderColor: activeStep >= i ? theme.hex : `rgba(${theme.rgb}, 0.22)`,
                  backgroundColor: activeStep >= i ? `rgba(${theme.deepRgb}, 0.25)` : "rgba(0,0,0,0.4)",
                  color: activeStep >= i ? "#FFFFFF" : "#64748B",
                  boxShadow: activeStep >= i ? `0 0 14px rgba(${theme.rgb}, 0.35)` : "none",
                }}
              >
                ● {ag}
              </div>
            ))}
          </div>
        </section>

        {/* TAB 1: ARENA AUDIT (BLUE) */}
        {activeTab === "memo" && (
          <div className="space-y-6">
            <div className="hud-panel p-6 space-y-4">
              <div className="flex flex-wrap gap-2.5">
                {presets.map((p) => (
                  <button
                    key={p.id}
                    onClick={() => setScenarioText(p.scenario)}
                    className="hud-chip px-3.5 py-2 text-xs font-mono text-slate-200 rounded-sm"
                  >
                    <span className="theme-text mr-1.5">[{p.sector}]</span>{p.title}
                  </button>
                ))}
              </div>
              <textarea
                rows={3}
                value={scenarioText}
                onChange={(e) => setScenarioText(e.target.value)}
                placeholder="Enter an AI deployment scenario to launch the 4-Agent Council..."
                className="w-full bg-[#020612]/80 border p-4 text-sm text-slate-100 outline-none"
                style={{ borderColor: `rgba(${theme.rgb}, 0.3)` }}
              />
              <div className="flex justify-end">
                <button disabled={loading} onClick={runFullAnalysis} className="btn-electric px-6 py-2.5 text-xs font-mono font-bold tracking-wider uppercase text-white disabled:opacity-50">
                  {loading ? "EXECUTING 4-AGENT COUNCIL..." : "LAUNCH GOVERNANCE AUDIT →"}
                </button>
              </div>
            </div>

            {analysis && sim && (
              <div className="space-y-8 pt-2">
                {/* 1. CLEARANCE & EXECUTIVE VERDICT */}
                <div className="hud-panel p-7 space-y-5">
                  <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-4">
                    <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
                      <span className={`px-3 py-1.5 border ${tBefore.cls}`}>BEFORE: {tBefore.label}</span>
                      <span className="theme-text text-sm">→</span>
                      <span className={`px-3 py-1.5 border ${tAfter.cls}`}>AFTER: {tAfter.label}</span>
                    </div>
                    <div className="flex items-center gap-3">
                      {elapsedMs && <span className="text-xs font-mono text-slate-400">LATENCY: <strong className="theme-text">{elapsedMs} ms</strong></span>}
                      <button
                        onClick={() => setActiveTab("lab")}
                        className="hud-chip px-3.5 py-1.5 text-xs font-mono theme-text rounded-sm"
                      >
                        Tweak in Lab →
                      </button>
                    </div>
                  </div>

                  <div className="space-y-3">
                    <span className="text-[11px] font-mono tracking-widest uppercase theme-text block">
                      CHRONICLE · EXECUTIVE GOVERNANCE MEMO
                    </span>
                    <h2 className="font-display text-2xl lg:text-3xl font-bold text-white tracking-tight">
                      {analysis.agent_1_extraction.scenario_title}
                    </h2>
                    <p
                      className="text-sm lg:text-base text-slate-100 leading-relaxed p-5 border rounded-sm"
                      style={{
                        backgroundColor: `rgba(${theme.deepRgb}, 0.16)`,
                        borderColor: `rgba(${theme.rgb}, 0.3)`,
                      }}
                    >
                      {analysis.agent_4_explanation.executive_verdict}
                    </p>
                  </div>
                </div>

                {/* ARBITER HITL APPEAL GATE (ONLY IF TRIGGERED) */}
                {analysis.agent_3_appeal?.appeal_required && (
                  <div className="hud-panel p-6 border-red-500/60 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-mono text-red-400 font-bold tracking-wider">
                        ARBITER · HITL APPEAL GATE ({analysis.agent_3_appeal.recommendation})
                      </span>
                      <span className="text-xs font-mono text-slate-400">STATISTICIAN OVERRIDE</span>
                    </div>
                    <p className="text-sm text-slate-200 leading-relaxed">{analysis.agent_3_appeal.audit_findings}</p>
                    <div className="flex gap-3 pt-1">
                      <button onClick={() => resolveAppeal("APPROVE")} className="px-4 py-2 bg-emerald-500 text-slate-950 font-mono text-xs font-bold">
                        ✓ APPROVE OVERRIDE
                      </button>
                      <button onClick={() => resolveAppeal("REJECT")} className="px-4 py-2 bg-slate-800 border border-slate-600 font-mono text-xs">
                        ✕ REJECT
                      </button>
                    </div>
                  </div>
                )}

                {/* 2. SPACIOUS 4-CARD KPI STRIP */}
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
                  {[
                    ["EFFECTIVE HARM (H_eff)", sim.baseline.rubric_h_eff.toFixed(3), sim.mitigated.rubric_h_eff.toFixed(3), `ΔH: ${sim.delta.delta_h} (-${sim.delta.risk_reduction_pct}% risk)`],
                    ["EFFICIENCY GAIN (B)", sim.baseline.utility.benefit_raw, sim.mitigated.utility.benefit_raw, `ΔB: ${sim.delta.delta_b >= 0 ? "+" : ""}${sim.delta.delta_b}`],
                    ["NET UTILITY (U)", sim.baseline.utility.utility.toFixed(3), sim.mitigated.utility.utility.toFixed(3), `ΔU: ${sim.delta.delta_u >= 0 ? "+" : ""}${sim.delta.delta_u}`],
                    ["ESCALATION PROB", `${(sim.baseline.ml.escalation_probability * 100).toFixed(1)}%`, `${(sim.mitigated.ml.escalation_probability * 100).toFixed(1)}%`, sim.delta.pareto_improved ? "✓ PARETO IMPROVED" : "TRADEOFF ZONE"],
                  ].map(([title, v0, v1, sub]) => (
                    <div key={title} className="hud-panel p-5 space-y-3 font-mono">
                      <span className="text-[10px] tracking-wider text-slate-400 block">{title}</span>
                      <div className="flex items-baseline gap-2.5">
                        <span className="text-sm text-slate-500 line-through">{v0}</span>
                        <span className="theme-text">→</span>
                        <span className="text-2xl font-bold text-white">{v1}</span>
                      </div>
                      <span className="text-xs theme-text block pt-1 border-t border-white/10">{sub}</span>
                    </div>
                  ))}
                </div>

                {/* 3. STANDALONE 2-COLUMN DEEP-DIVE ANALYSIS */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <div className="hud-panel p-6 space-y-3">
                    <span className="text-xs font-mono tracking-wider uppercase theme-text block">
                      01 · WHY HARM DROPPED (ΔH)
                    </span>
                    <p className="text-sm text-slate-300 leading-relaxed">
                      {analysis.agent_4_explanation.why_harm_changed}
                    </p>
                  </div>
                  <div className="hud-panel p-6 space-y-3">
                    <span className="text-xs font-mono tracking-wider uppercase theme-text block">
                      02 · SPEED VS. SAFETY TRADEOFF (ΔU)
                    </span>
                    <p className="text-sm text-slate-300 leading-relaxed">
                      {analysis.agent_4_explanation.benefit_tradeoff_analysis}
                    </p>
                  </div>
                </div>

                {/* 4. 2-COLUMN ENGINEERING SAFEGUARDS GRID */}
                <div className="space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-mono tracking-widest uppercase theme-text">
                      AEGIS-AUDITOR · RECOMMENDED ENGINEERING SAFEGUARDS
                    </h3>
                    <span className="text-[11px] font-mono text-slate-500">
                      {(analysis.agent_2_audit_mitigation.mitigations || []).length} INTERVENTIONS
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                    {(analysis.agent_2_audit_mitigation.mitigations || []).map((m, i) => (
                      <div key={i} className="hud-panel p-5 flex flex-col justify-between space-y-3">
                        <div className="space-y-2.5">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-display text-sm font-bold text-white">{m.stage}</span>
                            <span className="text-[10px] font-mono px-2.5 py-1 bg-black/50 border border-white/15 theme-text">
                              {m.parameter_targeted}
                            </span>
                          </div>
                          <p className="text-xs lg:text-sm text-slate-300 leading-relaxed">{m.action}</p>
                        </div>
                        <p className="text-[11px] font-mono text-slate-400 pt-3 border-t border-white/10">
                          Tradeoff: {m.expected_tradeoff}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

                {/* 5. FULL-WIDTH 4-MODEL ML ENSEMBLE TELEMETRY STRIP */}
                <div className="hud-panel p-6 space-y-4">
                  <span className="text-xs font-mono tracking-widest uppercase theme-text block">
                    4-MODEL ML ENSEMBLE TELEMETRY (POST-MITIGATION)
                  </span>
                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4 font-mono">
                    {[
                      ["RF Harm", sim.mitigated.ml.ml_harm_rf],
                      ["XGBoost Harm", sim.mitigated.ml.ml_harm_xgb],
                      ["Poly(2)+Ridge", sim.mitigated.ml.ml_harm_poly],
                      ["Escalation Logit", `${(sim.mitigated.ml.escalation_probability * 100).toFixed(1)}%`],
                      ["Benefit Ensemble", sim.mitigated.ml.ml_benefit_ensemble],
                    ].map(([label, val]) => (
                      <div key={label} className="p-4 bg-black/45 border border-white/10 space-y-1">
                        <span className="text-[10px] text-slate-400 block">{label}</span>
                        <span className="text-lg font-bold text-white">{val}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 2: COUNTERFACTUAL LAB (GREEN) */}
        {activeTab === "lab" && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 hud-panel p-6 space-y-5">
              <div className="flex justify-between items-center border-b border-white/10 pb-3">
                <h2 className="font-display text-lg font-bold">Counterfactual Parameter Sandbox</h2>
                <button disabled={!analysis || labLoading} onClick={runCustomSimulation} className="btn-electric px-4 py-2 text-xs font-mono text-white">
                  {labLoading ? "SIMULATING..." : "RE-SIMULATE →"}
                </button>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs font-mono">
                <div>
                  <label className="theme-text block mb-1">AI-Only Work %: {labKnobs.AI_Only_Work_Percentage}%</label>
                  <input type="range" min="10" max="90" step="5" value={labKnobs.AI_Only_Work_Percentage} onChange={(e) => setLabKnobs({ ...labKnobs, AI_Only_Work_Percentage: Number(e.target.value) })} className="w-full accent-emerald-400" />
                </div>
                {[
                  ["Human_Oversight_Level", "Human Oversight", ["NONE", "ON_REQUEST", "HUMAN_ON_LOOP", "HUMAN_IN_LOOP"]],
                  ["Human_Appeal_Mechanism", "Human Appeal", ["NONE", "LIMITED", "FULL"]],
                  ["Fallback_Mechanism", "Fallback", ["NO", "YES"]],
                  ["Continuous_Monitoring", "Monitoring", ["NO", "YES"]],
                  ["Transparency_Mechanism", "Transparency", ["NONE", "NOTICE_ONLY", "FULL"]],
                ].map(([k, lbl, opts]) => (
                  <div key={k}>
                    <label className="theme-text block mb-1">{lbl}</label>
                    <select value={labKnobs[k]} onChange={(e) => setLabKnobs({ ...labKnobs, [k]: e.target.value })} className="w-full bg-[#020612] border border-emerald-500/35 p-2 text-slate-100">
                      {opts.map((o) => <option key={o} value={o}>{o}</option>)}
                    </select>
                  </div>
                ))}
              </div>
              <label className="flex items-center gap-2 text-xs font-mono text-slate-300">
                <input type="checkbox" checked={includeSecondary} onChange={(e) => setIncludeSecondary(e.target.checked)} className="accent-emerald-400" />
                Add Secondary Cross-Impact Harm to Noisy-OR
              </label>
              {includeSecondary && (
                <div className="grid grid-cols-3 gap-3 text-xs font-mono">
                  <select value={secHarmCat} onChange={(e) => setSecHarmCat(e.target.value)} className="bg-[#020612] border border-emerald-500/35 p-2"><option value="DENIAL_OF_APPEAL">DENIAL_OF_APPEAL</option><option value="DATA_EXPOSURE">DATA_EXPOSURE</option></select>
                  <select value={secHarmStatus} onChange={(e) => setSecHarmStatus(e.target.value)} className="bg-[#020612] border border-emerald-500/35 p-2"><option value="CONFIRMED">CONFIRMED</option><option value="ALLEGED">ALLEGED</option></select>
                  <input type="number" min="1" max="5" value={secHarmRev} onChange={(e) => setSecHarmRev(e.target.value)} className="bg-[#020612] border border-emerald-500/35 p-2" />
                </div>
              )}
            </div>
            <div className="hud-panel p-5 space-y-3 font-mono text-xs">
              <span className="theme-text">LIVE DELTA</span>
              {labResult ? (
                <div className="space-y-2">
                  <div>H_eff: {labResult.simulation.baseline.rubric_h_eff.toFixed(3)} → <strong className="theme-text">{labResult.simulation.mitigated.rubric_h_eff.toFixed(3)}</strong></div>
                  <div>Utility U: {labResult.simulation.baseline.utility.utility.toFixed(3)} → <strong className="theme-text">{labResult.simulation.mitigated.utility.utility.toFixed(3)}</strong></div>
                  <p className="font-sans text-slate-300 pt-2">{labResult.agent_4_explanation?.executive_verdict}</p>
                </div>
              ) : <p className="text-slate-500 font-sans">Run an audit in Tab 01 first.</p>}
            </div>
          </div>
        )}

        {/* TAB 3: 3D TOPOLOGY MESH (RED) */}
        {activeTab === "mesh" && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 hud-panel p-5 space-y-3">
              <div className="flex justify-between items-center">
                <h2 className="font-display text-base font-bold">3D Governance Topology</h2>
                <div className="flex gap-2 font-mono text-xs">
                  <button onClick={() => setPlotMode("utility")} className={`px-3 py-1 border ${plotMode === "utility" ? "border-rose-400 bg-rose-600/30 text-rose-200" : "border-rose-500/20 text-slate-400"}`}>Utility (U)</button>
                  <button onClick={() => setPlotMode("harm")} className={`px-3 py-1 border ${plotMode === "harm" ? "border-rose-400 bg-rose-600/30 text-rose-200" : "border-rose-500/20 text-slate-400"}`}>Harm (H_eff)</button>
                </div>
              </div>
              <div id="plotly-3d-container" onClick={explainCurrentMesh} className="w-full h-[460px] bg-black/50 border border-rose-500/25" />
            </div>
            <div className="hud-panel p-5 space-y-3 text-xs">
              <div className="flex justify-between items-center border-b border-white/10 pb-2">
                <span className="font-mono theme-text">CHRONICLE · MESH AI</span>
                <button onClick={explainCurrentMesh} className="px-2.5 py-1 border border-rose-400/50 font-mono text-rose-300">EXPLAIN</button>
              </div>
              {meshLoading && <p className="font-mono theme-text animate-pulse">Analyzing 3D surface...</p>}
              {meshExplanation && !meshLoading && (
                <div className="space-y-2.5 text-slate-300">
                  <div className="p-3 bg-black/45 border border-white/10"><strong className="theme-text block font-mono">TOPOLOGY</strong>{meshExplanation.what_mesh_represents}</div>
                  <div className="p-3 bg-black/45 border border-white/10"><strong className="text-red-400 block font-mono">RISK CLIFF</strong>{meshExplanation.why_downhill}</div>
                  <div className="p-3 bg-black/45 border border-white/10"><strong className="text-emerald-400 block font-mono">OPTIMAL RIDGE</strong>{meshExplanation.why_uphill}</div>
                  <div className="p-3 bg-rose-950/50 border border-rose-400/40"><strong className="theme-text block font-mono">ACTION</strong>{meshExplanation.how_to_improve}</div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 4: MODEL BENCHMARKS (PURPLE) */}
        {activeTab === "verify" && metrics && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="hud-panel p-6 space-y-4">
              <h2 className="font-display text-lg font-bold">80/20 Held-Out ML Benchmarks</h2>
              <div className="grid grid-cols-2 gap-3 font-mono text-xs">
                {[
                  ["Harm RF", `R² ${metrics.metrics.harm_rf.r2}`, `MAE ${metrics.metrics.harm_rf.mae}`],
                  ["Harm XGBoost", `R² ${metrics.metrics.harm_xgb.r2}`, `MAE ${metrics.metrics.harm_xgb.mae}`],
                  ["Poly(2)+Ridge", `R² ${metrics.metrics.tradeoff_poly_ridge.r2}`, `MAE ${metrics.metrics.tradeoff_poly_ridge.mae}`],
                  ["Escalation Logit", `AUC ${metrics.metrics.escalation_logit.roc_auc}`, `Acc ${(metrics.metrics.escalation_logit.accuracy * 100).toFixed(1)}%`],
                  ["Benefit RF", `R² ${metrics.metrics.benefit_rf.r2}`, `MAE ${metrics.metrics.benefit_rf.mae}`],
                  ["Benefit Ridge", `R² ${metrics.metrics.benefit_ridge.r2}`, `MAE ${metrics.metrics.benefit_ridge.mae}`],
                ].map(([n, s, sub]) => (
                  <div key={n} className="p-3.5 bg-black/50 border border-purple-500/30">
                    <span className="text-slate-400 block text-[10px]">{n}</span>
                    <span className="text-base font-bold theme-text">{s}</span>
                    <span className="text-slate-500 block text-[10px]">{sub}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="hud-panel p-6 space-y-4 font-mono text-xs">
              <h2 className="font-display text-lg font-bold font-sans">RF Feature Importances</h2>
              {Object.entries(metrics.harm_feature_importances).slice(0, 6).map(([k, v]) => (
                <div key={k} className="space-y-1">
                  <div className="flex justify-between"><span>{k}</span><span className="theme-text">{(v * 100).toFixed(1)}%</span></div>
                  <div className="w-full h-1.5 bg-black/70">
                    <div className="h-full bg-gradient-to-r from-purple-600 to-fuchsia-400" style={{ width: `${Math.min(100, v * 100)}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </main>

      {/* DEV TELEMETRY DRAWER */}
      {devOpen && (
        <div className="fixed inset-0 z-50 flex">
          <div onClick={() => setDevOpen(false)} className="flex-1 bg-black/75 backdrop-blur-sm" />
          <aside className="w-full max-w-2xl h-full bg-[#030712] border-l p-6 overflow-y-auto space-y-4" style={{ borderColor: `rgba(${theme.rgb}, 0.3)` }}>
            <div className="flex justify-between items-center border-b border-white/10 pb-3">
              <span className="font-mono text-sm font-bold theme-text">AGENTICX 2.0 · LIVE JSON TELEMETRY</span>
              <button onClick={() => setDevOpen(false)} className="px-3 py-1 border border-white/20 font-mono text-xs">✕ CLOSE</button>
            </div>
            <pre className="p-4 bg-black/80 border border-white/10 text-[11px] font-mono text-slate-300 max-h-[80vh] overflow-auto">
              {analysis ? JSON.stringify(analysis, null, 2) : "Run an audit to inspect raw 4-agent telemetry."}
            </pre>
          </aside>
        </div>
      )}
    </div>
  );
}