# AEGIS-HIA V2: Zero-LLM-Math AI Governance & Counterfactual Harness

> **Deterministic Risk Arithmetic Meets an Adversarial 4-Agent Council to Safeguard AI in Social Life**
> Built by **Team Tempest** for **AGENTIC X 2.0: AI & Robotics Hackathon** (Future Tech Summit '26, AIRC · Woxsen University)
> **Track 1:** Agentic AI (Software) · **Tag:** AI in Social Life

[![Live Demo](https://img.shields.io/badge/Live_Arena-Vercel-000000?style=for-the-badge&logo=vercel)](https://aegis-v2-proto.vercel.app/)
[![Backend API](https://img.shields.io/badge/FastAPI_Engine-Render-46E3B7?style=for-the-badge&logo=render)](https://aegis-kxs4.onrender.com/api/health)
[![LLM](https://img.shields.io/badge/Groq-GPT--OSS--120B-F55036?style=for-the-badge)](https://groq.com/)
[![ML](https://img.shields.io/badge/ML-RF_%7C_XGBoost_%7C_Ridge_%7C_Logit-38BDF8?style=for-the-badge)](#5-four-family-machine-learning-ensemble)

---

## Live Deployments

| Component | Link |
| --- | --- |
| Interactive Frontend (AgenticX 2.0 Arena) | https://aegis-one-alpha.vercel.app/ |
| Backend API & Health Check | https://aegis-kxs4.onrender.com/api/health |
| Repository | https://github.com/anzar-hue/AEGIS.git |

---

## Tech Stack

- **Backend:** Python 3.11, FastAPI, NumPy, Pandas, scikit-learn, XGBoost
- **Frontend:** React 18, Vite
- **4-Agent Adversarial Council:** `SENTINEL` (Extractor) → `AEGIS-AUDITOR` (Critique & Safeguards) → `ARBITER` (HITL Gate) → `CHRONICLE` (Statistician & Policy Communicator)
- **3-Layer Resilient LLM Router:** Groq (`openai/gpt-oss-120b` → `openai/gpt-oss-20b` → `llama-3.3-70b-versatile`) with a 60s circuit breaker → Google Gemini failover (`gemini-3.5-flash-lite`) → offline deterministic fallback (`fallback_engine.py`)
- **Zero-LLM-Math Core:** Deterministic Python executing Quadratic Power Mean (q = 2), Evidence-Weighted Noisy-OR (H_arch + H_edge) and Concave/Convex Utility (U)
- **5 Global Governance Harnesses:** EU AI Act (Reg. 2024/1689), NIST AI RMF 1.0 & AI 600-1, ISO/IEC 42001, OWASP Top 10 for Agentic AI (2026) and India MeitY AI Governance Guidelines

---

## 1. Problem Statement & Core Innovation

In everyday social life, algorithmic harm rarely looks like science fiction. It looks like a **silent rejection** that a regular citizen cannot understand, challenge or reverse (scholarship e-KYC lockouts, ATS resume bias, gig-worker credit freezes). Standard AI evaluations fail in four ways:

1. **Static checklists cannot quantify engineering tradeoffs.** Compliance forms flag missing policies but cannot compute how much harm drops when AI-only automation is reduced from 80% to 35%.
2. **Linear averages mask severe harm.** A simple average (q = 1) lets mild dimensions (for example, short duration) dilute catastrophic, irreversible harm (for example, a permanent career or welfare lockout).
3. **Naive netting hides rights violations.** Subtracting harm from efficiency gains (`Benefit - Harm`) assumes perfect substitutability, implying that faster processing or lower cost can erase discrimination or denial of appeal.
4. **LLM math hallucinations.** Letting an LLM estimate risk scores directly produces non-reproducible, un-auditable numbers.

**AEGIS-HIA V2** enforces a strict **Zero-LLM-Math boundary**:

- **LLMs** handle *only* semantic extraction, contradiction auditing, input clarification and plain-English explanation.
- **Deterministic Python (`math_engine.py`) and a 4-family ML ensemble (`models/`)** compute 100% of the numbers: severity scoring, Noisy-OR compounding, utility calculation, counterfactual simulation and 3D topology generation.

---

## 2. System Architecture & the 4-Agent Council

```text
User Scenario / Preset + Affected Scale, Stakeholder Cohorts & Edge-Case Causes
        |
        v
+----------------------------------------------------------------------+
|  PRE-FLIGHT GUARD: CHRONICLE Text Sanitizer (/api/polish-text)       |
|  Cleans typos/jargon on custom drafts without altering presets.      |
+-------------------------------+--------------------------------------+
                                |
                                v
+----------------------------------------------------------------------+
|  AGENT 1: SENTINEL (Predicate & Parameter Extractor)                 |
|  Extracts deployment knobs (AI + Human + Collab = 100%), benefit     |
|  category, and 5-axis harm rubric levels (L1..L5). Zero LLM math.    |
+-------------------------------+--------------------------------------+
                                |
                                v
+----------------------------------------------------------------------+
|  DETERMINISTIC PYTHON MATH + 4-FAMILY ML ENGINE (Zero LLM Math)      |
|  - Quadratic Power Mean (q = 2) + ML Counterfactual Ratio Scaling    |
|  - Noisy-OR Compounding (Architectural H_arch + Edge-Case H_edge)    |
|  - Concave-Benefit / Convex-Harm Utility (U) scaled by Cohort Gamma  |
|  - Escalation Logit Feature Drivers + Live Math Telemetry Trace      |
+-------------------------------+--------------------------------------+
                                |
                                v
+----------------------------------------------------------------------+
|  AGENT 2: AEGIS-AUDITOR (Adversarial Auditor & Safeguard Architect)  |
|  Duty A: flags semantic contradictions in SENTINEL's rubric levels   |
|  Duty B: engineers control moves mapped to 5 Global Harnesses        |
+-------------------------------+--------------------------------------+
                                |
                 [If a mismatch is flagged]
                                |
                                v
+----------------------------------------------------------------------+
|  AGENT 3: ARBITER (Independent Verifier & HITL Appeal Gate)          |
|  Computes Original vs. Proposed H_eff and pauses for human Approve / |
|  Reject sign-off. Never silently overwrites baseline extraction.     |
+-------------------------------+--------------------------------------+
                                |
                                v
+----------------------------------------------------------------------+
|  AGENT 4: CHRONICLE (Statistician & Policy Communicator)             |
|  Explains current harm causes, multi-dimensional benefits, future    |
|  probable harms, escalation drivers, and 3D topology ridges/cliffs.  |
+----------------------------------------------------------------------+
```

---

## 3. Global Governance Harnesses & Industry Benchmark

Every safeguard and action plan generated by `AEGIS-AUDITOR` and `CHRONICLE` maps directly to five globally declared frameworks: **EU AI Act (Reg. 2024/1689)**, **NIST AI RMF 1.0 & AI 600-1**, **ISO/IEC 42001**, **OWASP Top 10 for Agentic Applications (2026)**, and **India AI Governance Guidelines (MeitY) & DPDP Act 2023**.

| Benchmark dimension | Regulatory checklists (NIST / ISO 42001) | Runtime guardrails (Azure / IBM / AWS) | Direct LLM-as-a-Judge | Linear matrices (q = 1, B - H) | AEGIS-HIA V2 (ours) |
| --- | --- | --- | --- | --- | --- |
| **Evaluation stage** | Qualitative pre-audit docs | Post-build runtime I/O filter | Ad-hoc prompt scoring | Static spreadsheet | **Pre-deployment architecture & counterfactual lab** |
| **Scoring determinism** | Subjective human review | Threshold classifiers | Non-deterministic variance | Deterministic linear | **Bit-identical Python math + 4-family ML ensemble** |
| **Irreversibility sensitivity** | Narrative labels | Binary allow/block | Inconsistent weights | Diluted by q = 1 average | **Amplified via Quadratic Power Mean (q = 2)** |
| **Multi-harm aggregation** | Narrative summary | Independent triggers | Unbounded summary | Overflow / non-monotonic | **Bounded, monotonic Noisy-OR (H_total in [0, 1])** |
| **Benefit vs. harm tradeoff** | Not modeled | Not modeled | Prose opinion | Linear substitutability | **Concave benefit (alpha = 0.75) / Convex harm (beta = 1.50)** |
| **Counterfactual simulation** | None | Threshold tuning | Hallucinated deltas | Manual recalculation | **Automated dH, dB, dU, 3D mesh & ±1 bounds** |
| **Adversarial & HITL gate** | Periodic external audit | Automated block | Single-pass rationalization | Single assessor | **4-Agent adversarial council + ARBITER HITL gate** |

---

## 4. Deterministic Mathematical Formulation (`backend/math_engine.py`)

### A. Quadratic Power Mean (q = 2) for individual harm severity

Each harm incident *k* is rated across five axes: **Nature, Magnitude, Scope, Duration, Reversibility**. Rubric levels $L_{k,j} \in \{1,2,3,4,5\}$ are normalized to $x_{k,j} = \frac{L_{k,j} - 1}{4} \in [0, 1]$, and severity is:

$$S_k = \left( \frac{1}{5} \sum_{j=1}^{5} x_{k,j}^{2} \right)^{1/2} \in [0, 1]$$

**Why q = 2?** By the generalized power mean inequality ($M_0 \le M_1 \le M_2 \le M_\infty$), the partial derivative

$$\frac{\partial S_k}{\partial x_{k,j}} = w_j \left(\frac{x_{k,j}}{S_k}\right)^{q-1}$$

amplifies extreme spikes (for example, irreversibility) instead of diluting them as an arithmetic mean (q = 1) does. It avoids collapsing to zero like a geometric mean (q → 0) and avoids discarding the other four dimensions like max(x).

### B. ML counterfactual ratio scaling

In mitigated states, the rule-adjusted severity $S_k^{\text{rule}}$ is modulated by the consensus RF + XGBoost predicted risk shift:

$$S_k^{\text{scaled}} = \text{clip}\!\left( S_k^{\text{rule}} \cdot \text{clip}\!\left( \frac{\hat{S}_{\text{ML}}(\text{mitigated})}{\max(\hat{S}_{\text{ML}}(\text{baseline}), \epsilon)}, 0.70, 1.30 \right), 0, 1 \right)$$

### C. Evidence-weighted Noisy-OR compound harm ($H_{\text{arch}} + H_{\text{edge}}$)

Architectural harm ($H_{\text{arch}}$) is kept separate from operational / adversarial edge-case harm ($H_{\text{edge}}$), for example *Prompt Injection*, *Hallucination*, *Reckless AI Use* and *Tool Misuse*. Unverified assertions are discounted with epistemic weights $c_k$:

$$H_{\text{arch}} = 1 - \prod_{k=1}^{m} \left(1 - c_k S_k^{\text{scaled}}\right), \qquad H_{\text{total}} = 1 - \left(1 - H_{\text{arch}}\right)\prod_{e} \left(1 - c_e S_e\right)$$

| Confirmation status | Epistemic weight $c_k$ |
| --- | --- |
| `CONFIRMED` | 1.00 |
| `ALLEGED` | 0.25 |
| `SUSPECTED` | 0.20 |
| `UNKNOWN` | 0.10 |
| `CONTRADICTED` | 0.00 |

### D. Concave-benefit / convex-harm governance utility (U)

Benefits are normalized against the empirical 95th percentile ($P_{95}$) per benefit category, giving $B_{\text{norm}} \in [0, 1]$:

$$U = B_{\text{norm}}^{\alpha} - \gamma(\text{Stakes}, \text{Cohort}) \cdot H_{\text{total}}^{\beta}, \qquad \alpha = 0.75,\; \beta = 1.50$$

- **Concave benefit ($\alpha < 1$):** diminishing societal returns from marginal speed or cost gains.
- **Convex harm penalty ($\beta > 1$):** penalties rise sharply as harm rises, scaled by $\gamma \in [1.00, 1.50]$ according to decision stakes and stakeholder cohort.

### E. Frontier deployment clearance tiers

Every audit classifies both the **Baseline** and **Mitigated** configurations into four operational clearance levels:

| Tier | Condition | Operational meaning |
| --- | --- | --- |
| **TIER 4 · BLOCKED** | $H_{\text{total}} \ge 0.72$ or $U < -0.10$ | Unacceptable harm or negative societal utility; deployment halted |
| **TIER 3 · HITL HOLD** | $H_{\text{total}} \ge 0.50$ or $U < 0.05$ | Mandatory Human-in-the-Loop approval and safeguard redesign |
| **TIER 2 · GUARDRAILED** | $0.25 \le H_{\text{total}} < 0.50$ | Permitted with active monitoring, fallback and user appeal controls |
| **TIER 1 · CLEARED** | $H_{\text{total}} < 0.25$ and $U \ge 0.05$ | Low compounded harm with positive net societal utility |

---

## 5. Four-Family Machine Learning Ensemble

Implemented in `backend/train_models.py`. All models use scikit-learn `Pipeline` + `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric knobs, `OneHotEncoder(handle_unknown="ignore")` for categorical governance controls). They are evaluated on an 80/20 held-out split and serialized to `backend/models/*.joblib`.

| Model family | Target | Metric 1 | Metric 2 | Role in the counterfactual engine |
| --- | --- | --- | --- | --- |
| **RandomForestRegressor** (`harm_rf`) | Harm severity S | R² = 0.4511 | MAE = 0.0784 | Non-linear harm prediction and normalized feature importances |
| **XGBRegressor** (`harm_xgb`) | Harm severity S | R² = 0.4505 | MAE = 0.0789 | Boosted-tree ensemble paired with RF for ML ratio scaling |
| **Polynomial(2) + Ridge** (`tradeoff_poly`) | Harm severity S | R² = 0.4419 | MAE = 0.0802 | Smooth differentiable tradeoff curve (alpha = 100) |
| **LogisticRegression** (`escalation_logit`) | High risk (S >= 0.60) | ROC-AUC = 0.8331 | Accuracy = 76.73% | Calibrated crisis probability and log-odds feature drivers |
| **RandomForestRegressor** (`benefit_rf`) | Benefit raw value | R² = 0.6445 | MAE = 7.4191 | Non-linear operational benefit predictor |
| **Ridge Regression** (`benefit_ridge`) | Benefit raw value | R² = 0.5742 | MAE = 8.0555 | Regularized linear benefit baseline (alpha = 10) |

---

## 6. Dataset Schema (`data/`)

The empirical layer separates **deployment conditions** from **realized outcomes** across five relational CSV tables:

| File | Contents |
| --- | --- |
| `AI_DEPLOYMENT.csv` | Sector, work split (`AI_Only`, `Human_Only`, `Collaborative`, `Actual_Replacement`), accuracy, exposure count and 8 governance controls |
| `INCIDENT_CASES.csv` | Incident metadata linked to deployments, with explicit `SYNTHETIC` vs. `DOCUMENTED` provenance tags |
| `CASE_HARMS.csv` | Harm category, parent group, axis (`SOVEREIGNTY` vs. `EMPLOYMENT`) and confirmation status |
| `CASE_HARM_ATTRIBUTES.csv` | Five-axis severity ratings (`L1..L5`) and computed power-mean severity scores |
| `CASE_BENEFITS.csv` | Independent operational benefit categories and raw gains (never subtracted linearly from harm) |

---

## 7. Frontend: Tactical Minimalism 5-Page Workspace (`frontend/`)

1. **01 · Audit Intake:** curated presets, custom scenario editor with pre-flight **Polish & Clarify**, **Affected Headcount & Stakeholder Cohort** selector (live gamma preview) and **Probable / Confirmed Edge-Case Causes** selector.
2. **02 · Governance Verdict:** 4 KPI cards (Clearance Tier, H_eff split into H_arch + H_edge, Utility U, Escalation Probability), the **ARBITER** HITL Appeal Gate and **CHRONICLE**'s brief (*Current Harms & Why*, *Multi-Dimensional Benefits*, *Future Probable Harms Forecast*, *Escalation Log-Odds Drivers + 1-Click Fastest Fix* and *Global Harness Action Plan*).
3. **03 · Counterfactual Lab:** interactive engineering control sliders and dropdowns, a **"What Changed" Delta Diff Banner** and **±1-Level Sensitivity Bounds**.
4. **04 · 3D Risk Topology:** interactive drag-to-rotate 3D surface mesh (toggleable between **Utility U** and **Harm H_eff**) paired with Chronicle's topology interpretation.
5. **05 · Benchmarks & Math Telemetry (`Tab` shortcut):** live step-by-step equation trace with exact substituted numbers from the active audit, alongside 4-family ML benchmarks.

---

## 8. API Reference (`backend/server.py`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend status, active LLM provider/model and preset cache telemetry |
| `GET` | `/api/presets` | Curated real-world AI deployment presets |
| `GET` | `/api/edge-causes` | OWASP/NIST edge-case cause catalog and stakeholder cohort gamma floors |
| `GET` | `/api/model-metrics` | ML benchmarks, feature importances and P95 benefit normalizers |
| `POST` | `/api/polish-text` | Pre-flight Chronicle sanitizer for custom scenario drafts |
| `POST` | `/api/analyze` | Full 4-agent council + deterministic math/ML audit (with preset cache fallback) |
| `POST` | `/api/simulate-custom` | Live counterfactual re-simulation from custom Counterfactual Lab knobs |
| `POST` | `/api/approve-appeal` | Resolves the Arbiter's HITL appeal (`APPROVE` or `REJECT`) and recalculates telemetry |
| `POST` | `/api/surface-3d` | Scenario-specific 3D utility and harm surface coordinates |
| `POST` | `/api/explain-graph` | Chronicle explains the 3D surface's risk cliff and optimal governance ridge |
| `POST` | `/api/chat` | Context-aware Chronicle Q&A grounded in live session telemetry |

---

## 9. Project Structure

```text
AEGIS/
├── backend/
│   ├── models/                # 6 trained .joblib models + model_metadata.json
│   ├── agents.py              # 4-agent council (SENTINEL, AEGIS-AUDITOR, ARBITER, CHRONICLE)
│   ├── build_preset_cache.py  # Pre-computes preset_cache.json for zero-latency demo fallback
│   ├── fallback_engine.py     # Layer 3 offline deterministic extractor & Chronicle synthesizer
│   ├── llm_client.py          # Groq primary + 60s circuit breaker + Gemini failover router
│   ├── math_engine.py         # Power mean, ML ratio scaling, Noisy-OR, utility U, 3D surface
│   ├── preset_cache.json      # Pre-computed benchmark preset responses
│   ├── server.py              # Hardened FastAPI REST endpoints + rate limiting
│   ├── train_models.py        # 4-family ML training and benchmarking pipeline
│   └── requirements.txt
├── data/                      # 5 relational CSV datasets
├── frontend/
│   ├── index.html             # Inter + JetBrains Mono typography & root mount
│   └── src/
│       ├── App.jsx            # 5-page Tactical Minimalism workspace + 3D mesh + Ask Chronicle
│       └── index.css          # Matte dark design tokens, collapsible rail & diff flash styles
├── generate_dataset.py
├── generator_ground_truth.json
└── README.md
```

---

## 10. Business Model (B2B Governance-as-a-Service)

AEGIS-HIA is designed as a high-margin **B2B SaaS + CI/CD Governance API** targeting regulated verticals (BFSI/Fintech, HR-Tech, EdTech, Healthcare and GovTech) that face mandatory conformity assessments under the **EU AI Act**, **ISO/IEC 42001** and **India MeitY** guidelines.

| Tier | Target buyer | Pricing | Core value proposition |
| --- | --- | --- | --- |
| **Developer CI/CD API** | AI Engineering & MLOps teams | $149 – $499 / month | REST API plugged into GitHub Actions / CI pipelines to auto-gate model and agent releases before deployment |
| **Enterprise Governance SaaS** | Mid-market & enterprise risk / compliance teams | $18,000 – $48,000 / year | Multi-seat workspace, custom policy weights (alpha, beta, gamma), immutable `ARBITER` HITL audit trails and private ML retraining on internal logs |
| **Conformity & Liability Packs** | External auditors & AI liability insurers | $5,000 – $12,000 / audit | Standardized impact dossiers, ±1 sensitivity bounds and 3D topology receipts for procurement and underwriting |

- **Unit economics:** core risk arithmetic and tabular ML inference run in lightweight deterministic Python rather than expensive multi-turn LLM chains, so estimated software gross margins reach roughly 78%–85%.

---

## 11. Scope & Future Vision

- **Academic research & peer-reviewed publication:** formalizing the Zero-LLM-Math framework as an empirical research benchmark, adding **Split Conformal Prediction** for distribution-free 90% uncertainty intervals, **hyperparameter sensitivity analyses** across (q, alpha, beta) and **Structural Causal Models (Do-Calculus)** on longitudinal deployment logs.
- **Persistent audit database & RBAC login:** integrating a production relational database (PostgreSQL) with role-based access control for compliance officers, ML engineers and auditors, so every submitted report, human override and counterfactual run enriches the training corpus.
- **Empathetic, public-betterment decision support:** enhancing the agent council with socio-contextual reasoning that weighs human dignity, lived vulnerability and public welfare, guiding institutions toward decisions that uplift citizens rather than optimizing narrow efficiency metrics.
- **Evolution toward world-aware AI ("World AI"):** expanding AEGIS-HIA from pre-deployment architecture snapshots into a **World-Model Governance Simulator** that anticipates downstream societal ripple effects, economic feedback loops and real-world institutional interactions before autonomous agents act at scale.

---

## 12. Local Setup & Deployment

### Backend

```bash
cd backend
pip install -r requirements.txt
```

Create `backend/.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_MODEL_PRIMARY=openai/gpt-oss-120b
GROQ_MODEL_FALLBACK=openai/gpt-oss-20b
PRESET_CACHE_MODE=first
```

*(Optional)* retrain the ML ensemble:

```bash
python train_models.py
```

Start the FastAPI server:

```bash
uvicorn server:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### Cloud deployment

- **Render (backend):** root directory `backend`. Start command: `uvicorn server:app --host 0.0.0.0 --port $PORT`. Set `GROQ_API_KEY`, `GEMINI_API_KEY`, `PRESET_CACHE_MODE=first` and `RATE_ANALYZE_PER_MIN=25`.
- **Vercel (frontend):** root directory `frontend`. Set `VITE_API_BASE=https://aegis-kxs4.onrender.com` and redeploy.

---

## 13. Limitations

- **Synthetic & documented training benchmark.** The ML metrics above come from mostly synthetic records plus documented cases. They show that the pipeline works, not real-world accuracy. The severity target is itself computed from rubric levels, so the models learn the generator's structure. Production deployments require calibration on domain-specific historical incident logs.
- **Ordinal rule assumptions.** Rubric level adjustments triggered by engineering controls rely on explicit ordinal step assumptions bounded by ±1-level sensitivity intervals, not on causal estimates from randomized interventions.
- **Conditional independence in Noisy-OR.** Noisy-OR compounding assumes conditional independence across simultaneous harms as a conservative baseline. Correlated multi-harm cascades are earmarked for Copula/Choquet extensions.
- **Decision support only.** AEGIS-HIA is a pre-deployment socio-technical harness that informs human reviewers. It complements, rather than replaces, runtime prompt firewalls and human accountability.