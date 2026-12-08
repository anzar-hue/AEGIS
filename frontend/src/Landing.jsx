import React, { useEffect, useRef, useState } from "react";

const SLIDE_IDS = ["hero", "problem", "council", "math", "launch"];
const SLIDE_LABELS = ["Overview", "Social Risk", "4-Agent Core", "Zero-LLM-Math", "Launch Arena"];

const HARM_CASES = [
  {
    tag: "RECRUITMENT · ATS",
    title: "Silent Resume Lockouts",
    note: "Rigid automated keyword filters reject qualified tier-2/tier-3 graduates with zero human review or appeal channel.",
    metric: "85%",
    metricLabel: "Unreviewed auto-rejection",
    severity: 82,
  },
  {
    tag: "PUBLIC WELFARE · DBT",
    title: "Biometric & e-KYC Exclusions",
    note: "Minor name-spelling mismatches silently freeze scholarships and welfare transfers for thousands of eligible students.",
    metric: "18,000+",
    metricLabel: "Citizens silently locked out",
    severity: 91,
  },
  {
    tag: "FINTECH · GIG ECONOMY",
    title: "Proxy-Bias Account Freezes",
    note: "Automated fraud models block micro-loans and UPI accounts for gig workers based on location proxies with no fallback.",
    metric: "0%",
    metricLabel: "Human recourse available",
    severity: 86,
  },
];

const AGENT_PIPELINE = [
  {
    num: "01",
    name: "SENTINEL",
    role: "Semantic Extractor",
    desc: "Parses raw deployment narratives into structured knobs and 5-axis rubric levels (L1–L5). Strictly forbidden from doing arithmetic.",
  },
  {
    num: "02",
    name: "MATH & ML CORE",
    role: "Zero-LLM-Math Engine",
    desc: "Deterministic Python executes q=2 Power Mean, Noisy-OR compounding, Convex Utility, and 6 trained ML models with 0.00 variance.",
  },
  {
    num: "03",
    name: "AEGIS-AUDITOR",
    role: "Adversarial Challenger",
    desc: "Audits Sentinel against raw text, flags under-estimated harms, and engineers safeguards mapped to global governance clauses.",
  },
  {
    num: "04",
    name: "ARBITER",
    role: "Human-in-the-Loop Gate",
    desc: "When Sentinel and Auditor disagree, Arbiter halts and demands explicit human Approve / Reject sign-off. Never silently overrides.",
  },
  {
    num: "05",
    name: "CHRONICLE",
    role: "Statistician Brief",
    desc: "Translates deterministic deltas, escalation log-odds drivers, future probable harms, and 3D topology cliffs into plain English.",
  },
];

const MATH_PILLARS = [
  {
    code: "STEP 01 · SPIKE SENSITIVITY",
    title: "Quadratic Power Mean (q = 2)",
    formula: "S_k = √( (1/5) · Σ x_{k,j}² )",
    note: "Linear averages (q = 1) let mild duration dilute permanent, irreversible harm. q = 2 amplifies extreme spikes smoothly across all five rubric axes.",
  },
  {
    code: "STEP 02 · COMPOUNDING",
    title: "Evidence-Weighted Noisy-OR",
    formula: "H_total = 1 − (1 − H_arch) · Π(1 − c_e S_e)",
    note: "Separates deployment design flaws from runtime edge cases (Prompt Injection, Hallucination, Drift) while discounting unverified claims.",
  },
  {
    code: "STEP 03 · HUMAN DIGNITY",
    title: "Concave-Benefit / Convex-Harm",
    formula: "U = B_norm^0.75 − γ(Cohort) · H_total^1.50",
    note: "Enforces diminishing returns on raw speed and accelerating penalties on severe harm—scaled upward when vulnerable citizens are affected.",
  },
];

const HARNESSES = [
  "EU AI Act (Annex III & Art. 14)",
  "NIST AI RMF 1.0 & AI 600-1",
  "ISO/IEC 42001 (AIMS)",
  "OWASP Agentic Top 10 (2026)",
  "India MeitY AI Governance",
];

export default function Landing({ presets = [], onLaunch }) {
  const scrollRef = useRef(null);
  const [activeSlide, setActiveSlide] = useState(0);

  useEffect(() => {
    const root = scrollRef.current;
    if (!root) return;

    const revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
          }
        });
      },
      { root, threshold: 0.12 }
    );

    const slideObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const idx = SLIDE_IDS.indexOf(entry.target.id);
            if (idx !== -1) setActiveSlide(idx);
          }
        });
      },
      { root, threshold: 0.45 }
    );

    root.querySelectorAll(".reveal").forEach((el) => revealObserver.observe(el));
    root.querySelectorAll(".landing-slide").forEach((el) => slideObserver.observe(el));

    return () => {
      revealObserver.disconnect();
      slideObserver.disconnect();
    };
  }, []);

  const scrollToSlide = (id) => {
    const el = scrollRef.current?.querySelector(`#${id}`);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <div className="landing-root" ref={scrollRef}>
      {/* Sticky Minimal Top Navigation */}
      <header className="landing-nav">
        <div className="landing-brand" onClick={() => scrollToSlide("hero")}>
          <span className="landing-crest">Æ</span>
          <div>
            <div className="landing-brand-name">AEGIS-HIA</div>
            <div className="landing-brand-sub">Pre-Deployment Governance Harness</div>
          </div>
        </div>

        <nav className="landing-nav-links">
          {SLIDE_IDS.map((id, idx) => (
            <button
              key={id}
              className={`landing-nav-link ${activeSlide === idx ? "active" : ""}`}
              onClick={() => scrollToSlide(id)}
            >
              <span className="mono">0{idx + 1}</span> {SLIDE_LABELS[idx]}
            </button>
          ))}
        </nav>

        <button className="landing-btn-gold" onClick={() => onLaunch()}>
          Launch Audit Arena
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
            <path d="M5 12h14M13 5l7 7-7 7" />
          </svg>
        </button>
      </header>

      {/* Right-Side Slideshow Progress Dots */}
      <aside className="slide-rail" aria-label="Slide navigation">
        {SLIDE_IDS.map((id, idx) => (
          <button
            key={id}
            className={`slide-dot ${activeSlide === idx ? "active" : ""}`}
            onClick={() => scrollToSlide(id)}
            title={SLIDE_LABELS[idx]}
          >
            <span className="slide-dot-label">{SLIDE_LABELS[idx]}</span>
            <span className="slide-dot-pip" />
          </button>
        ))}
      </aside>

      {/* ===================================================================
          SLIDE 01 · HERO SHOWCASE (Immediately visible on load)
         =================================================================== */}
      <section id="hero" className="landing-slide landing-hero">
        <div className="landing-inner hero-grid">
          <div className="hero-copy">
            <div className="landing-eyebrow">
              <span className="eyebrow-dot" />
              AGENTIC X 2.0 · AI IN SOCIAL LIFE · ZERO-LLM-MATH
            </div>
            <h1 className="landing-h1">
              Audit autonomous AI <span className="gold-text">before</span> it harms a single citizen.
            </h1>
            <p className="landing-lead">
              AEGIS-HIA separates language reasoning from risk arithmetic. Multi-agent councils extract and challenge deployment architecture, while deterministic Python equations and a 6-model ML ensemble simulate counterfactual harm and societal utility.
            </p>

            <div className="hero-actions">
              <button className="landing-btn-gold landing-btn-lg" onClick={() => onLaunch()}>
                Start Pre-Deployment Audit
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                  <path d="M5 12h14M13 5l7 7-7 7" />
                </svg>
              </button>
              <button className="landing-btn-ghost landing-btn-lg" onClick={() => scrollToSlide("problem")}>
                Explore Architecture ↓
              </button>
            </div>

            <div className="hero-stats">
              <div className="hero-stat">
                <div className="hero-stat-val mono">0.00</div>
                <div className="hero-stat-lbl">LLM Arithmetic Variance</div>
              </div>
              <div className="hero-stat">
                <div className="hero-stat-val mono">4-Agent</div>
                <div className="hero-stat-lbl">Adversarial HITL Council</div>
              </div>
              <div className="hero-stat">
                <div className="hero-stat-val mono">6 ML</div>
                <div className="hero-stat-lbl">RF · XGB · Ridge · Logit</div>
              </div>
              <div className="hero-stat">
                <div className="hero-stat-val mono">5 Global</div>
                <div className="hero-stat-lbl">Governance Harnesses</div>
              </div>
            </div>
          </div>

          {/* Crisp Visual Proof Card (No raster photo needed) */}
          <div className="hero-visual">
            <div className="visual-card">
              <div className="visual-card-head">
                <span className="mono" style={{ color: "var(--l-gold)" }}>PRE-DEPLOYMENT CLEARANCE PREVIEW</span>
                <span className="visual-pill-live">DETERMINISTIC ENGINE</span>
              </div>

              <div className="visual-shield-row">
                <svg className="visual-shield-svg" viewBox="0 0 120 120" fill="none">
                  <circle cx="60" cy="60" r="54" stroke="rgba(224,179,102,0.18)" strokeDasharray="4 4" />
                  <circle cx="60" cy="60" r="40" stroke="rgba(224,179,102,0.32)" />
                  <path
                    d="M60 18L94 31V58C94 80 79 97 60 104C41 97 26 80 26 58V31L60 18Z"
                    fill="rgba(224,179,102,0.09)"
                    stroke="#e0b366"
                    strokeWidth="2"
                  />
                  <path d="M46 60L56 70L76 48" stroke="#e0b366" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <div className="visual-metrics-col">
                  <div className="vm-row">
                    <span>Baseline Deployment</span>
                    <strong className="mono" style={{ color: "#e57373" }}>TIER 4 · BLOCKED</strong>
                  </div>
                  <div className="vm-bar"><div className="vm-fill-red" style={{ width: "84%" }} /></div>

                  <div className="vm-row" style={{ marginTop: "12px" }}>
                    <span>After Counterfactual Safeguards</span>
                    <strong className="mono" style={{ color: "#e0b366" }}>TIER 2 · GUARDRAILED</strong>
                  </div>
                  <div className="vm-bar"><div className="vm-fill-gold" style={{ width: "34%" }} /></div>
                </div>
              </div>

              <div className="visual-formula-strip mono">
                <div><span>H_eff:</span> 0.812 → <b>0.318</b></div>
                <div><span>Utility U:</span> −0.29 → <b>+0.41</b></div>
                <div><span>ΔH:</span> <b>−60.8%</b></div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ===================================================================
          SLIDE 02 · THE SOCIAL PROBLEM
         =================================================================== */}
      <section id="problem" className="landing-slide">
        <div className="landing-inner">
          <div className="slide-header reveal reveal-up">
            <div className="slide-kicker mono">02 · WHY AEGIS EXISTS</div>
            <h2 className="landing-h2">Algorithmic harm rarely announces itself. It happens quietly.</h2>
            <p className="landing-sub">
              Static compliance PDFs cannot measure architectural tradeoffs, linear spreadsheets let speed cancel out rights violations, and prompting an LLM to guess risk scores produces non-reproducible numbers.
            </p>
          </div>

          <div className="landing-grid-3">
            {HARM_CASES.map((item, idx) => (
              <article
                key={item.title}
                className="editorial-card reveal reveal-up"
                style={{ transitionDelay: `${idx * 110}ms` }}
              >
                <div className="editorial-tag mono">{item.tag}</div>
                <h3>{item.title}</h3>
                <p>{item.note}</p>
                <div className="editorial-meter-block">
                  <div className="editorial-metric-row">
                    <span className="editorial-big-num mono">{item.metric}</span>
                    <span className="editorial-metric-lbl">{item.metricLabel}</span>
                  </div>
                  <div className="vm-bar">
                    <div className="vm-fill-copper" style={{ width: `${item.severity}%` }} />
                  </div>
                </div>
              </article>
            ))}
          </div>
        </div>
      </section>

      {/* ===================================================================
          SLIDE 03 · 4-AGENT ADVERSARIAL COUNCIL
         =================================================================== */}
      <section id="council" className="landing-slide">
        <div className="landing-inner">
          <div className="slide-header reveal reveal-up">
            <div className="slide-kicker mono">03 · SYSTEM ARCHITECTURE</div>
            <h2 className="landing-h2">Adversarial verification with a strict Zero-LLM-Math boundary.</h2>
            <p className="landing-sub">
              Language models read, challenge, and explain. Deterministic Python and trained ML ensembles calculate every single risk, utility, and escalation score—with a mandatory human gate on disagreements.
            </p>
          </div>

          <div className="council-track">
            {AGENT_PIPELINE.map((node, idx) => (
              <div
                key={node.name}
                className={`council-node reveal ${idx % 2 === 0 ? "reveal-left" : "reveal-right"} ${
                  node.num === "02" ? "council-node-core" : ""
                }`}
                style={{ transitionDelay: `${idx * 90}ms` }}
              >
                <div className="council-num mono">{node.num}</div>
                <div className="council-title">{node.name}</div>
                <div className="council-role mono">{node.role}</div>
                <p className="council-desc">{node.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ===================================================================
          SLIDE 04 · DETERMINISTIC MATH & GLOBAL HARNESSES
         =================================================================== */}
      <section id="math" className="landing-slide">
        <div className="landing-inner">
          <div className="slide-header reveal reveal-up">
            <div className="slide-kicker mono">04 · MATHEMATICAL & REGULATORY RIGOR</div>
            <h2 className="landing-h2">Equations engineered so efficiency never erases human dignity.</h2>
            <p className="landing-sub">
              Every score is auditable down to its substituted inputs in the live Math Telemetry Console and mapped directly to worldwide AI governance standards.
            </p>
          </div>

          <div className="landing-grid-3">
            {MATH_PILLARS.map((m, idx) => (
              <div
                key={m.title}
                className="math-pillar-card reveal reveal-scale"
                style={{ transitionDelay: `${idx * 110}ms` }}
              >
                <div className="editorial-tag mono">{m.code}</div>
                <h3>{m.title}</h3>
                <div className="math-eq mono">{m.formula}</div>
                <p>{m.note}</p>
              </div>
            ))}
          </div>

          <div className="harness-strip reveal reveal-up" style={{ transitionDelay: "220ms" }}>
            <div className="mono harness-strip-label">ALIGNED GLOBAL HARNESSES</div>
            <div className="harness-pills">
              {HARNESSES.map((h) => (
                <span key={h} className="harness-pill">
                  {h}
                </span>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* ===================================================================
          SLIDE 05 · LAUNCH CASE DECK
         =================================================================== */}
      <section id="launch" className="landing-slide landing-final">
        <div className="landing-inner">
          <div className="slide-header reveal reveal-up">
            <div className="slide-kicker mono">05 · ENTER THE COMMAND ARENA</div>
            <h2 className="landing-h2">Open a real-world deployment case or audit your own.</h2>
            <p className="landing-sub">
              Pick any benchmark scenario below to launch straight into the 5-page governance workspace—or write a custom deployment report with cohort scale and edge-case attribution.
            </p>
          </div>

          <div className="preset-launch-grid reveal reveal-up" style={{ transitionDelay: "120ms" }}>
            {presets.map((p) => (
              <button key={p.id} className="preset-launch-card" onClick={() => onLaunch(p)}>
                <span className="preset-launch-sector mono">{p.sector}</span>
                <span className="preset-launch-title">{p.title}</span>
                <span className="preset-launch-cta mono">Inspect case →</span>
              </button>
            ))}
            <button className="preset-launch-card preset-launch-custom" onClick={() => onLaunch()}>
              <span className="preset-launch-sector mono">CUSTOM REPORT</span>
              <span className="preset-launch-title">Draft Your Own AI Deployment</span>
              <span className="preset-launch-cta mono">Open blank intake →</span>
            </button>
          </div>

          <footer className="landing-footer reveal reveal-up">
            <span>AEGIS-HIA V2 · Team Tempest</span>
            <span className="mono">Deterministic Python Math · Groq + Gemini Failover · 3D Counterfactual Topology</span>
          </footer>
        </div>
      </section>
    </div>
  );
}