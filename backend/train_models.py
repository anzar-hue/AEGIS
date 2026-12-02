import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR.parent / "data"
MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

NUM_COLS = [
    "AI_Only_Work_Percentage",
    "Human_Only_Work_Percentage",
    "Collaborative_Work_Percentage",
    "Actual_Replacement_Percentage",
    "AI_Accuracy",
    "Exposure_Count",
]

CAT_COLS = [
    "Field",
    "AI_Capability_Level",
    "Human_Oversight_Level",
    "Independent_Audit",
    "Privacy_Safeguards",
    "Security_Controls",
    "Transparency_Mechanism",
    "Human_Appeal_Mechanism",
    "Continuous_Monitoring",
    "Fallback_Mechanism",
    "Data_Sensitivity_Class",
    "Decision_Stakes_Level",
    "Population_Vulnerability_Level",
]


def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ]
    )


def aggregate_feature_importances(preprocessor, importances, num_cols, cat_cols):
    ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    cat_feature_names = list(ohe.get_feature_names_out(cat_cols))
    all_names = list(num_cols) + cat_feature_names

    grouped = {col: 0.0 for col in num_cols + cat_cols}
    for name, imp in zip(all_names, importances):
        if name in num_cols:
            grouped[name] += float(imp)
        else:
            for col in cat_cols:
                if name.startswith(f"{col}_"):
                    grouped[col] += float(imp)
                    break

    total = sum(grouped.values()) or 1.0
    normalized = {k: round(v / total, 4) for k, v in grouped.items()}
    return dict(sorted(normalized.items(), key=lambda item: item[1], reverse=True))


def main():
    print(f"Loading datasets from {DATA_DIR} ...")
    dep = pd.read_csv(DATA_DIR / "AI_DEPLOYMENT.csv")
    ben = pd.read_csv(DATA_DIR / "CASE_BENEFITS.csv")
    attr = pd.read_csv(DATA_DIR / "CASE_HARM_ATTRIBUTES.csv")
    harms = pd.read_csv(DATA_DIR / "CASE_HARMS.csv")
    inc = pd.read_csv(DATA_DIR / "INCIDENT_CASES.csv")

    df = (
        harms.merge(attr, on="Case_Harm_ID")
        .merge(inc, on="Case_ID")
        .merge(dep, on="Deployment_ID", how="left", suffixes=("", "_dep"))
    )
    df["Sev"] = df["Employment_Severity"].fillna(df["Sovereignty_Severity"])
    df_ml = df.dropna(subset=["Sev", "Deployment_ID"]).copy()

    harm_cat_cols = CAT_COLS + ["Harm_Category", "Harm_Dimension"]
    X_harm = df_ml[NUM_COLS + harm_cat_cols]
    y_sev = df_ml["Sev"]
    y_high_risk = (df_ml["Sev"] >= 0.60).astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(X_harm, y_sev, test_size=0.2, random_state=42)

    # MODEL 1: Counterfactual Harm Simulators (RandomForest + XGBoost)
    rf_harm = Pipeline([
        ("pre", build_preprocessor(NUM_COLS, harm_cat_cols)),
        ("model", RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)),
    ])
    rf_harm.fit(X_tr, y_tr)
    rf_preds = rf_harm.predict(X_te)

    xgb_harm = Pipeline([
        ("pre", build_preprocessor(NUM_COLS, harm_cat_cols)),
        ("model", XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42)),
    ])
    xgb_harm.fit(X_tr, y_tr)
    xgb_preds = xgb_harm.predict(X_te)

    joblib.dump(rf_harm, MODELS_DIR / "harm_rf.joblib")
    joblib.dump(xgb_harm, MODELS_DIR / "harm_xgb.joblib")

    rf_importances = aggregate_feature_importances(
        rf_harm.named_steps["pre"],
        rf_harm.named_steps["model"].feature_importances_,
        NUM_COLS,
        harm_cat_cols,
    )

    # MODEL 2: Non-Linear Tradeoff Curve (Polynomial + Ridge)
    poly_harm = Pipeline([
        ("pre", build_preprocessor(NUM_COLS, harm_cat_cols)),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("model", Ridge(alpha=100.0)),
    ])
    poly_harm.fit(X_tr, y_tr)
    poly_preds = poly_harm.predict(X_te)
    joblib.dump(poly_harm, MODELS_DIR / "tradeoff_poly.joblib")

    # MODEL 3: High-Risk Escalation Classifier (Logistic Regression)
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        X_harm, y_high_risk, test_size=0.2, random_state=42, stratify=y_high_risk
    )
    logit_esc = Pipeline([
        ("pre", build_preprocessor(NUM_COLS, harm_cat_cols)),
        ("model", LogisticRegression(max_iter=1000, C=1.0)),
    ])
    logit_esc.fit(Xc_tr, yc_tr)
    esc_preds = logit_esc.predict(Xc_te)
    esc_probs = logit_esc.predict_proba(Xc_te)[:, 1]
    joblib.dump(logit_esc, MODELS_DIR / "escalation_logit.joblib")

    # MODEL 4: Counterfactual Benefit Simulators (Ridge + RandomForest)
    ben_dep = ben.dropna(subset=["Deployment_ID", "Benefit_Raw_Value"]).merge(
        dep, on="Deployment_ID", how="inner"
    )
    ben_cat_cols = CAT_COLS + ["Benefit_Category"]
    X_ben = ben_dep[NUM_COLS + ben_cat_cols]
    y_ben = ben_dep["Benefit_Raw_Value"]

    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(X_ben, y_ben, test_size=0.2, random_state=42)

    ridge_ben = Pipeline([
        ("pre", build_preprocessor(NUM_COLS, ben_cat_cols)),
        ("model", Ridge(alpha=10.0)),
    ])
    ridge_ben.fit(Xb_tr, yb_tr)
    ridge_ben_preds = ridge_ben.predict(Xb_te)

    rf_ben = Pipeline([
        ("pre", build_preprocessor(NUM_COLS, ben_cat_cols)),
        ("model", RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)),
    ])
    rf_ben.fit(Xb_tr, yb_tr)
    rf_ben_preds = rf_ben.predict(Xb_te)

    joblib.dump(ridge_ben, MODELS_DIR / "benefit_ridge.joblib")
    joblib.dump(rf_ben, MODELS_DIR / "benefit_rf.joblib")

    benefit_p95 = (
        ben.dropna(subset=["Benefit_Raw_Value"])
        .groupby("Benefit_Category")["Benefit_Raw_Value"]
        .quantile(0.95)
        .round(2)
        .to_dict()
    )

    metadata = {
        "dataset_rows": {
            "harm_ml_rows": int(len(df_ml)),
            "benefit_ml_rows": int(len(ben_dep)),
            "deployments": int(len(dep)),
        },
        "metrics": {
            "harm_rf": {
                "r2": round(float(r2_score(y_te, rf_preds)), 4),
                "mae": round(float(mean_absolute_error(y_te, rf_preds)), 4),
            },
            "harm_xgb": {
                "r2": round(float(r2_score(y_te, xgb_preds)), 4),
                "mae": round(float(mean_absolute_error(y_te, xgb_preds)), 4),
            },
            "tradeoff_poly_ridge": {
                "r2": round(float(r2_score(y_te, poly_preds)), 4),
                "mae": round(float(mean_absolute_error(y_te, poly_preds)), 4),
            },
            "escalation_logit": {
                "accuracy": round(float(accuracy_score(yc_te, esc_preds)), 4),
                "roc_auc": round(float(roc_auc_score(yc_te, esc_probs)), 4),
            },
            "benefit_ridge": {
                "r2": round(float(r2_score(yb_te, ridge_ben_preds)), 4),
                "mae": round(float(mean_absolute_error(yb_te, ridge_ben_preds)), 4),
            },
            "benefit_rf": {
                "r2": round(float(r2_score(yb_te, rf_ben_preds)), 4),
                "mae": round(float(mean_absolute_error(yb_te, rf_ben_preds)), 4),
            },
        },
        "harm_feature_importances": rf_importances,
        "benefit_p95_normalizers": benefit_p95,
    }

    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n=== TRAINING COMPLETE — SAVED TO {MODELS_DIR} ===")
    print(json.dumps(metadata["metrics"], indent=2))


if __name__ == "__main__":
    main()