# AEGIS-HIA: AgenticX 2.0 Governance & Counterfactual Risk Engine

> **Zero-LLM-Math Multi-Agent AI Impact Assessment Platform**
> Built by **Team Tempest** for **AGENTIC X 2.0: AI & Robotics Hackathon** (Future Tech Summit '26, AIRC · Woxsen University)
> **Track 1:** Agentic AI (Software) · **Tag:** AI in Social Life

[![Live Demo](https://img.shields.io/badge/Live_Arena-Vercel-000000?style=for-the-badge&logo=vercel)](https://aegis-v2-proto.vercel.app/)
[![Backend API](https://img.shields.io/badge/FastAPI_Engine-Render-46E3B7?style=for-the-badge&logo=render)](https://aegis-kxs4.onrender.com/api/health)
[![LLM](https://img.shields.io/badge/Groq-GPT--OSS--120B-F55036?style=for-the-badge)](https://groq.com/)
[![ML](https://img.shields.io/badge/ML-RF_%7C_XGBoost_%7C_Ridge_%7C_Logit-38BDF8?style=for-the-badge)](#4-four-family-machine-learning-ensemble)

---

## Live Deployments

| Component | Link |
| --- | --- |
| Interactive Frontend (AgenticX 2.0 Arena) | https://aegis-one-alpha.vercel.app/ |
| Backend API & Health Check | https://aegis-kxs4.onrender.com/api/health |
| Repository | https://github.com/anzar-hue/AEGIS.git |

---

## 1. Problem Statement & Core Innovation

Standard AI impact evaluations fail in three ways:

1. **Linear averages mask severe harm.** A simple average (q = 1) lets mild dimensions (for example, short duration) dilute catastrophic, irreversible harm (for example, a permanent career or welfare lockout).
2. **Naive netting hides rights violations.** Subtracting harm from efficiency gains (`Benefit - Harm`) assumes perfect substitutability, implying that faster processing or lower cost can erase discrimination or denial of appeal.
3. **LLM math hallucinations.** Letting an LLM estimate risk scores directly produces non-reproducible, un-auditable numbers.

**AEGIS-HIA V2** enforces a strict **Zero-LLM-Math boundary**:

- **LLMs** (Groq `openai/gpt-oss-120b`, with `openai/gpt-oss-20b` as fallback) handle *only* semantic extraction, clinical mismatch auditing, mitigation engineering and plain-English explanation.
- **Deterministic Python (`math_engine.py`) and a 4-family ML ensemble (`models/`)** execute all severity scoring, Noisy-OR compounding, utility calculation, counterfactual simulation and 3D topology generation.

---

## 2. System Architecture & the 4-Agent Council

```text
User Scenario / Preset
        |
        v
+----------------------------------------------------------------------+
|  AGENT 1: SENTINEL (Predicate & Parameter Extractor)                 |
|  Extracts deployment knobs (AI + Human + Collab = 100%), harm        |
|  predicates, and 5-axis rubric levels (L1..L5).                      |
+-------------------------------+--------------------------------------+
                                |
                                v
+----------------------------------------------------------------------+
|  DETERMINISTIC PYTHON MATH + 4-FAMILY ML ENGINE (Zero LLM Math)      |
|  - Quadratic Power Mean (q = 2)  - Evidence-Weighted Noisy-OR        |
|  - Concave-Benefit / Convex-Harm Utility (U)                         |
|  - 6 trained models (RF, XGBoost, Poly+Ridge, Logistic, Benefit RF,  |
|    Benefit Ridge)                                                    |
+-------------------------------+--------------------------------------+
                                |
                                v
+----------------------------------------------------------------------+
|  AGENT 2: AEGIS-AUDITOR (Clinical Auditor & Mitigation Architect)    |
|  Duty A: flags semantic contradictions in SENTINEL's rubric levels   |
|  Duty B: engineers 3-4 concrete technical safeguards -> new knobs    |
+-------------------------------+--------------------------------------+
                                |
                 [If a mismatch is flagged]
                                |
                                v
+----------------------------------------------------------------------+
|  AGENT 3: ARBITER (Independent Verifier & HITL Appeal Gate)          |
|  Computes Original vs. Proposed H_eff and pauses for a human         |
|  statistician Approve / Reject. Never silently overwrites.           |
+-------------------------------+--------------------------------------+
                                |
                                v
+----------------------------------------------------------------------+
|  AGENT 4: CHRONICLE (Statistician & Math Communicator)               |
|  Explains dH, dB, dU, escalation-probability shifts and 3D surface   |
|  topology (risk cliffs vs. optimal governance ridges).               |
+----------------------------------------------------------------------+
```

---

## 3. Deterministic Mathematical Formulation (`backend/math_engine.py`)

### A. Quadratic Power Mean (q = 2) for individual harm severity

Each harm incident *k* is evaluated across five dimensions: **Nature, Magnitude, Scope, Duration, Reversibility**. Rubric levels $L_{k,j} \in \{1,2,3,4,5\}$ are normalized to $x_{k,j} = \frac{L_{k,j} - 1}{4} \in [0, 1]$, and severity is:

$$S_k = \left( \frac{1}{5} \sum_{j=1}^{5} x_{k,j}^{2} \right)^{1/2} \in [0, 1]$$

**Why q = 2?** By the generalized power mean inequality ($M_0 \le M_1 \le M_2 \le M_\infty$), the partial derivative

$$\frac{\partial S_k}{\partial x_{k,j}} = w_j \left(\frac{x_{k,j}}{S_k}\right)^{q-1}$$

amplifies extreme spikes (for example, irreversibility) instead of diluting them as an arithmetic mean (q = 1) does. It avoids collapsing to zero like a geometric mean (q → 0) and avoids discarding the other four dimensions like max(x).

### B. Evidence-weighted Noisy-OR compound harm

Multiple harms in one deployment are compounded within $[0, 1]$ while discounting unverified assertions:

$$H_{\text{eff}} = 1 - \prod_{k} \left(1 - c_k S_k\right)$$

| Confirmation status | Epistemic weight $c_k$ |
| --- | --- |
| `CONFIRMED` | 1.00 |
| `ALLEGED` | 0.25 |
| `SUSPECTED` | 0.20 |
| `UNKNOWN` | 0.10 |
| `CONTRADICTED` | 0.00 |

### C. Concave-benefit / convex-harm governance utility (U)

Benefits are normalized against the empirical 95th percentile ($P_{95}$) per benefit category, giving $B_{\text{norm}} \in [0, 1]$:

$$U = B_{\text{norm}}^{\alpha} - \gamma(\text{Stakes}, \text{Vulnerability}) \cdot H_{\text{eff}}^{\beta}, \qquad \alpha = 0.75,\; \beta = 1.50$$

- **Concave benefit ($\alpha < 1$):** diminishing societal returns from marginal speed or cost gains.
- **Convex harm penalty ($\beta > 1$):** penalties rise sharply as harm rises, scaled by $\gamma \in [1.00, 1.50]$ according to decision stakes and population vulnerability.

### D. Frontier deployment clearance tiers

Every audit classifies both the **Baseline** and **Mitigated** configurations into four operational clearance levels:

| Tier | Condition |
| --- | --- |
| **TIER 4 · BLOCKED** | $H_{\text{eff}} \ge 0.72$ or $U < -0.10$ |
| **TIER 3 · HITL HOLD** | $H_{\text{eff}} \ge 0.50$ or $U < 0.05$ |
| **TIER 2 · GUARDRAILED** | $0.25 \le H_{\text{eff}} < 0.50$ |
| **TIER 1 · CLEARED** | $H_{\text{eff}} < 0.25$ and $U \ge 0.05$ |

---

## 4. Four-Family Machine Learning Ensemble

Implemented in `backend/train_models.py`. All models use scikit-learn `Pipeline` + `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric knobs, `OneHotEncoder(handle_unknown="ignore")` for categorical governance controls). They are evaluated on an 80/20 held-out split and serialized to `backend/models/*.joblib`.

| Model family | Target | Metric 1 | Metric 2 | Role in the counterfactual engine |
| --- | --- | --- | --- | --- |
| **RandomForestRegressor** (`harm_rf`) | Harm severity S | R² = 0.4511 | MAE = 0.0784 | Non-linear harm prediction and normalized feature importances |
| **XGBRegressor** (`harm_xgb`) | Harm severity S | R² = 0.4505 | MAE = 0.0789 | Boosted-tree ensemble paired with RF for harm consensus |
| **Polynomial(2) + Ridge** (`tradeoff_poly_ridge`) | Harm severity S | R² = 0.4419 | MAE = 0.0802 | Smooth non-linear tradeoff curve (alpha = 100) |
| **LogisticRegression** (`escalation_logit`) | High risk (S >= 0.60) | ROC-AUC = 0.8331 | Accuracy = 76.73% | Predicts escalation probability P(S >= 0.60 given X) |
| **RandomForestRegressor** (`benefit_rf`) | Benefit raw value | R² = 0.6445 | MAE = 7.4191 | Non-linear operational benefit predictor |
| **Ridge Regression** (`benefit_ridge`) | Benefit raw value | R² = 0.5742 | MAE = 8.0555 | Regularized linear benefit baseline (alpha = 10) |

---

## 5. Dataset Schema (`data/`)

The empirical layer separates **deployment conditions** from **realized outcomes** across five relational CSV tables:

| File | Contents |
| --- | --- |
| `AI_DEPLOYMENT.csv` | Sector, automation split (`AI_Only`, `Human_Only`, `Collaborative`, `Actual_Replacement`), accuracy, exposure count and 8 governance controls |
| `INCIDENT_CASES.csv` | Case metadata linking incidents to deployments, with explicit `SYNTHETIC` vs. `DOCUMENTED` provenance |
| `CASE_HARMS.csv` | Harm category, axis (`SOVEREIGNTY` vs. `EMPLOYMENT`) and confirmation status |
| `CASE_HARM_ATTRIBUTES.csv` | Five-dimension severity levels and computed severity scores |
| `CASE_BENEFITS.csv` | Independent benefit categories and raw gains (never subtracted directly from harm) |

> **Epistemic transparency:** the prototype ML models are trained on structured synthetic records plus a small set of documented records, for methodological validation only. The architecture is designed to ingest real institutional audit logs without modifying the mathematical core.

---

## 6. Frontend: AgenticX 2.0 Command Arena (`frontend/`)

**Four-page dynamic lighting system.** The entire UI (live HTML5 Canvas circuit pulses, clickable lightning arcs, radial glows, magnetic crosshair cursor and dynamic SVG shield favicon) shifts by workspace:

1. **01. Arena Audit (Electric Blue):** presets, 4-agent live council tracker, Frontier Clearance Banner, Arbiter HITL Appeal Gate, executive memo, engineering safeguards grid and a 5-slot ML telemetry strip.
2. **02. Counterfactual Lab (Neon Emerald):** interactive governance sliders and dropdowns, plus optional secondary cross-impact harm injection into Noisy-OR.
3. **03. 3D Topology Mesh (Crimson Red):** interactive Plotly WebGL 3D surface (X = AI-only work %, Y = oversight tier, Z = U or H_eff) with **Click-to-Explain** powered by Chronicle.
4. **04. Model Benchmarks (Cyber Purple):** live 80/20 held-out R² / MAE / AUC metrics and normalized RandomForest feature-importance bars.

**Other UI features**

- **Mission-control left rail:** Active Audit HUD (persists scenario telemetry across tabs) and session run history in `localStorage` for instant demo switching.
- **Developer Telemetry Inspector (`TAB` key):** slide-over console showing the active Groq model ID, pipeline latency and raw JSON state payloads.

---

## 7. API Reference (`backend/server.py`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend status, LLM provider and active Groq model ID |
| `GET` | `/api/presets` | Curated real-world AI deployment presets |
| `GET` | `/api/model-metrics` | 80/20 ML benchmarks, RF feature importances and P95 normalizers |
| `POST` | `/api/analyze` | Full 4-agent council (SENTINEL, MATH/ML, AUDITOR, ARBITER, CHRONICLE) |
| `POST` | `/api/simulate-custom` | Live counterfactual re-simulation from custom Counterfactual Lab knobs |
| `POST` | `/api/approve-appeal` | Resolves the Arbiter's HITL appeal (`APPROVE` or `REJECT`) and recalculates telemetry |
| `POST` | `/api/surface-3d` | Scenario-specific 3D utility and harm mesh coordinates |
| `POST` | `/api/explain-graph` | Chronicle explains the 3D surface's risk cliff and optimal ridge |
| `POST` | `/api/chat` | Chronicle policy and statistics Q&A grounded in live telemetry |

---

## 8. Project Structure

```text
AEGIS/
├── backend/
│   ├── models/                # 6 trained .joblib models + model_metadata.json
│   ├── agents.py              # 4-agent council (SENTINEL, AEGIS-AUDITOR, ARBITER, CHRONICLE)
│   ├── llm_client.py          # Groq client (gpt-oss-120b -> gpt-oss-20b fallback)
│   ├── math_engine.py         # Power mean, Noisy-OR, utility U, 3D surface, ML inference
│   ├── server.py              # FastAPI REST endpoints
│   ├── train_models.py        # 4-family ML training and 80/20 benchmarking pipeline
│   └── requirements.txt
├── data/                      # 5 relational CSV datasets
├── frontend/
│   ├── index.html             # Tailwind, Plotly.js, Space Grotesk, JetBrains Mono
│   └── src/
│       ├── App.jsx            # AgenticX 2.0 Arena HUD + canvas circuit engine
│       └── index.css          # Dynamic 4-theme CSS variables and tactical HUD styles
├── generate_dataset.py
├── generator_ground_truth.json
└── README.md
```

---

## 9. Local Setup & Running

### Backend

```bash
cd backend
pip install -r requirements.txt
```

Create `backend/.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL_PRIMARY=openai/gpt-oss-120b
GROQ_MODEL_FALLBACK=openai/gpt-oss-20b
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

---

## 10. Deployment Configuration

- **Render (backend):** set `GROQ_API_KEY`, `GROQ_MODEL_PRIMARY=openai/gpt-oss-120b` and `GROQ_MODEL_FALLBACK=openai/gpt-oss-20b`. Start command (from the `backend` root): `uvicorn server:app --host 0.0.0.0 --port $PORT`.
- **Vercel (frontend):** set `VITE_API_BASE=https://aegis-kxs4.onrender.com` and redeploy.

---

## 11. Scope & Limitations

- **Synthetic data.** The ML metrics above come from a mostly synthetic dataset. They show that the pipeline works, not real-world accuracy. The severity target is itself computed from rubric levels, so the models learn the generator's structure.
- **Rubric levels are judgements.** The 1-5 levels (assigned by the extraction agent or by an annotator) are not expert-rated or inter-rater tested. The math layer is deterministic, but its inputs are not independently validated.
- **Association, not causation.** Counterfactual simulations show how model outputs change with the governance settings. They do not prove causal effects.
- **Decision support only.** AEGIS-HIA informs human reviewers. It does not decide whether an AI system should be deployed.

---

## 12. Round 2 In-Person Sprint Roadmap (Dec 9, 2026)

- **Chronicle Interactive Statistician Mode:** a conversational statistician drawer wired to `/api/chat` for real-time questions about formulas, partial derivatives and scenario sensitivities.
- **Conformal / bootstrap uncertainty bounds:** upgrade point estimates to distribution-free prediction intervals.
- **CSV Evidence Inspector:** a read-only paginated table explorer for auditing the underlying deployment rows inside the Arena.