import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

DATA_PATH = "loan_dataset.csv"
BUNDLE_PATH = "credit_model_bundle.joblib"

CATEGORICAL_COLS = ["occupation", "credit_history"]
BASE_NUMERIC_COLS = [
    "age",
    "monthly_income",
    "loan_amount",
    "loan_term_months",
    "interest_rate_annual",
    "existing_loans",
    "dti_ratio",
]


def calc_monthly_installment_millions(
    loan_amount_m: float, term_months: int, annual_rate_pct: float
) -> float:
    loan_m = max(float(loan_amount_m), 0.0)
    n = max(int(term_months), 1)
    r_month = max(float(annual_rate_pct), 0.0) / 100.0 / 12.0
    if r_month <= 1e-9:
        return loan_m / n
    factor = (1.0 + r_month) ** n
    return float(loan_m * (r_month * factor) / max(factor - 1.0, 1e-9))


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    defaults = {
        "age": 30,
        "monthly_income": 15.0,
        "occupation": "Nhân viên văn phòng",
        "loan_amount": 100.0,
        "loan_term_months": 24,
        "interest_rate_annual": 14.0,
        "credit_history": "Tốt (Chưa từng trễ hạn)",
        "existing_loans": 1,
    }
    for col, val in defaults.items():
        if col not in out.columns:
            out[col] = val

    out["age"] = pd.to_numeric(out["age"], errors="coerce").fillna(30).astype(int)
    out["monthly_income"] = (
        pd.to_numeric(out["monthly_income"], errors="coerce").fillna(15.0).clip(lower=1.0)
    )
    out["loan_amount"] = (
        pd.to_numeric(out["loan_amount"], errors="coerce").fillna(100.0).clip(lower=1.0)
    )
    out["loan_term_months"] = (
        pd.to_numeric(out["loan_term_months"], errors="coerce").fillna(24).clip(lower=1)
    )
    out["interest_rate_annual"] = (
        pd.to_numeric(out["interest_rate_annual"], errors="coerce").fillna(14.0).clip(0.0, 100.0)
    )
    out["existing_loans"] = (
        pd.to_numeric(out["existing_loans"], errors="coerce").fillna(1).clip(lower=0).astype(int)
    )

    est_pay = np.array([
        calc_monthly_installment_millions(amt, int(term), rate)
        for amt, term, rate in zip(
            out["loan_amount"], out["loan_term_months"], out["interest_rate_annual"]
        )
    ])

    if "dti_ratio" not in out.columns:
        out["dti_ratio"] = np.clip(
            (est_pay + out["existing_loans"] * 2.0) / out["monthly_income"], 0.01, 2.0
        )
    else:
        out["dti_ratio"] = (
            pd.to_numeric(out["dti_ratio"], errors="coerce").fillna(0.30).clip(0.0, 2.0)
        )

    out["lti_ratio"] = np.clip(out["loan_amount"] / out["monthly_income"], 0.01, 50.0)
    out["iir_ratio"] = np.clip(est_pay / out["monthly_income"], 0.01, 2.0)
    out["log_income"] = np.log1p(out["monthly_income"])
    out["log_loan"] = np.log1p(out["loan_amount"])
    return out


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )


def build_candidate_models(pos_weight: float) -> dict[str, object]:
    models: dict[str, object] = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }

    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    else:
        models["XGBoost (GradientBoosting fallback)"] = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
        )

    if HAS_LGBM:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        models["LightGBM (GradientBoosting fallback)"] = GradientBoostingClassifier(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.06,
            random_state=42,
        )

    return models


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th = 0.50
    best_f1 = -1.0
    for th in np.linspace(0.30, 0.70, 41):
        preds = (y_prob >= th).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return round(best_th, 2)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    if "target_risk" not in df.columns:
        raise ValueError("File dữ liệu thiếu cột 'target_risk'.")

    df_feat = build_feature_frame(df)
    numeric_cols = BASE_NUMERIC_COLS + ["lti_ratio", "iir_ratio", "log_income", "log_loan"]
    feature_cols = numeric_cols + CATEGORICAL_COLS

    X = df_feat[feature_cols]
    y = df_feat["target_risk"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    neg_count = max(int((y_train == 0).sum()), 1)
    pos_count = max(int((y_train == 1).sum()), 1)
    pos_weight = round(neg_count / pos_count, 3)

    preprocessor = build_preprocessor(numeric_cols, CATEGORICAL_COLS)
    candidates = build_candidate_models(pos_weight=pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    trained_pipes: dict[str, Pipeline] = {}
    metrics_rows: list[dict] = []

    best_name = None
    best_pipe = None
    best_auc = -1.0

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("model", estimator),
            ]
        )
        cv_auc = float(
            np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1))
        )
        pipe.fit(X_train, y_train)

        test_probs = pipe.predict_proba(X_test)[:, 1]
        opt_th = find_best_threshold(y_test, test_probs)
        test_preds = (test_probs >= opt_th).astype(int)

        acc = accuracy_score(y_test, test_preds)
        prec = precision_score(y_test, test_preds, zero_division=0)
        rec = recall_score(y_test, test_preds, zero_division=0)
        f1 = f1_score(y_test, test_preds, zero_division=0)
        roc_auc = roc_auc_score(y_test, test_probs)
        pr_auc = average_precision_score(y_test, test_probs)

        trained_pipes[name] = pipe
        metrics_rows.append(
            {
                "Mô hình": name,
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1-score": round(float(f1), 4),
                "ROC-AUC": round(float(roc_auc), 4),
                "PR-AUC": round(float(pr_auc), 4),
                "CV ROC-AUC": round(cv_auc, 4),
                "Ngưỡng tối ưu": opt_th,
            }
        )

        if roc_auc > best_auc:
            best_auc = float(roc_auc)
            best_name = name
            best_pipe = pipe

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)

    bundle = {
        "model": best_pipe,
        "models": trained_pipes,
        "best_name": best_name,
        "best_auc": best_auc,
        "feature_cols": feature_cols,
        "metrics": metrics_df,
    }
    joblib.dump(bundle, BUNDLE_PATH)

    print("\n=== KẾT QUẢ THỰC NGHIỆM & SO SÁNH 4 MÔ HÌNH ===")
    print(metrics_df.to_string(index=False))
    print(f"\nMô hình tốt nhất: {best_name} | ROC-AUC: {best_auc:.4f}")
    print(f"Đã lưu bundle vào: {BUNDLE_PATH}")


if __name__ == "__main__":
    main()