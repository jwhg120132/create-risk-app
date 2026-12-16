from datetime import datetime
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Hệ thống dự đoán khả năng trả nợ",
    page_icon="📊",
    layout="wide",
)

BUNDLE_PATH = "credit_model_bundle.joblib"
DATASET_PATH = "loan_dataset.csv"
HISTORY_PATH = "evaluation_history.csv"

OCCUPATIONS = [
    "Nhân viên văn phòng",
    "Kinh doanh / Tự do",
    "Kỹ thuật / Công nghệ",
    "Sản xuất / Lao động phổ thông",
]

LOAN_TERMS = [6, 12, 24, 36, 48, 60]

CREDIT_HISTORIES = [
    "Tốt (Chưa từng trễ hạn)",
    "Khá (Trễ hạn nhẹ < 7 ngày)",
    "Trung bình (Trễ hạn 7-30 ngày)",
    "Kém (Quá hạn > 30 ngày)",
]

STRATEGIES = [
    "Cân bằng (50% khoản vay)",
    "An toàn / Giảm nhẹ (25% khoản vay)",
    "Giữ nguyên (100% khoản vay)",
]

PRESETS = {
    "Hồ sơ tốt (Rủi ro thấp)": {
        "age": 31,
        "monthly_income": 24.0,
        "occupation": "Kỹ thuật / Công nghệ",
        "loan_amount": 120.0,
        "loan_term_months": 36,
        "interest_rate_annual": 11.5,
        "credit_history": "Tốt (Chưa từng trễ hạn)",
        "existing_loans": 1,
        "manual_dti": False,
        "dti_ratio": 0.22,
    },
    "Hồ sơ rủi ro cao": {
        "age": 24,
        "monthly_income": 9.0,
        "occupation": "Kinh doanh / Tự do",
        "loan_amount": 250.0,
        "loan_term_months": 12,
        "interest_rate_annual": 22.0,
        "credit_history": "Kém (Quá hạn > 30 ngày)",
        "existing_loans": 4,
        "manual_dti": True,
        "dti_ratio": 0.78,
    },
}

SAMPLE_BATCH_CSV = (
    "age,monthly_income,occupation,loan_amount,loan_term_months,interest_rate_annual,credit_history,existing_loans,dti_ratio\n"
    "32,25.0,Kỹ thuật / Công nghệ,120.0,36,11.5,Tốt (Chưa từng trễ hạn),1,0.20\n"
    "25,10.0,Kinh doanh / Tự do,220.0,12,22.0,Kém (Quá hạn > 30 ngày),4,0.75\n"
    "29,16.5,Nhân viên văn phòng,150.0,24,15.0,Khá (Trễ hạn nhẹ < 7 ngày),2,0.42\n"
)


@st.cache_resource
def load_bundle():
    if not os.path.exists(BUNDLE_PATH):
        return None
    return joblib.load(BUNDLE_PATH)


@st.cache_data
def load_dataset():
    if not os.path.exists(DATASET_PATH):
        return pd.DataFrame()
    return pd.read_csv(DATASET_PATH)


def format_millions_dot(millions_val: float) -> str:
    """Định dạng số triệu có dấu chấm phân tách hàng nghìn (vd: 1000 -> 1.000 triệu)."""
    val = float(millions_val)
    if abs(val - round(val)) < 1e-9:
        s = f"{int(round(val)):,}".replace(",", ".")
    else:
        s = f"{val:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{s} triệu"


def format_vnd_full(millions_val: float) -> str:
    """Quy đổi từ triệu VNĐ sang VNĐ đầy đủ có dấu chấm phân tách hàng nghìn (vd: 1000 -> 1.000.000.000 VNĐ)."""
    vnd_int = int(round(float(millions_val) * 1_000_000))
    return f"{vnd_int:,}".replace(",", ".") + " VNĐ"


def calc_monthly_installment(
    loan_amount_m: float, term_months: int, annual_rate_pct: float
) -> float:
    """Tính tiền trả góp ước tính/tháng (triệu VNĐ) gồm cả gốc và lãi."""
    loan_m = max(float(loan_amount_m), 0.0)
    n = max(int(term_months), 1)
    r_month = max(float(annual_rate_pct), 0.0) / 100.0 / 12.0
    if r_month <= 1e-9:
        return loan_m / n
    factor = (1.0 + r_month) ** n
    return float(loan_m * (r_month * factor) / max(factor - 1.0, 1e-9))


def _map_history_severity(history_val) -> int:
    s = str(history_val)
    if "Kém" in s:
        return 3
    if "Trung bình" in s:
        return 2
    if "Khá" in s:
        return 1
    return 0


def init_form_state():
    defaults = {
        "age": 28,
        "monthly_income": 16.0,
        "occupation": OCCUPATIONS[0],
        "loan_amount": 120.0,
        "loan_term_months": 24,
        "interest_rate_annual": 14.0,
        "credit_history": CREDIT_HISTORIES[0],
        "existing_loans": 1,
        "manual_dti": False,
        "custom_dti": 0.30,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(preset_name: str):
    p = PRESETS[preset_name]
    st.session_state["age"] = p["age"]
    st.session_state["monthly_income"] = p["monthly_income"]
    st.session_state["occupation"] = p["occupation"]
    st.session_state["loan_amount"] = p["loan_amount"]
    st.session_state["loan_term_months"] = p["loan_term_months"]
    st.session_state["interest_rate_annual"] = p["interest_rate_annual"]
    st.session_state["credit_history"] = p["credit_history"]
    st.session_state["existing_loans"] = p["existing_loans"]
    st.session_state["manual_dti"] = p["manual_dti"]
    st.session_state["custom_dti"] = p["dti_ratio"]


def classify_result(prob_risk: float) -> tuple[str, str, str]:
    if prob_risk < 0.35:
        return "Có khả năng trả nợ", "Thấp", "success"
    elif prob_risk < 0.60:
        return "Cần xem xét thêm (Rủi ro trung bình)", "Trung bình", "warning"
    else:
        return "Có nguy cơ chậm hoặc không trả nợ", "Cao", "error"


def calc_auto_dti(record: dict) -> float:
    est_installment = calc_monthly_installment(
        record["loan_amount"],
        record["loan_term_months"],
        record.get("interest_rate_annual", 14.0),
    )
    return round(
        float(
            np.clip(
                (est_installment + record["existing_loans"] * 2.0)
                / max(record["monthly_income"], 1.0),
                0.01,
                2.0,
            )
        ),
        3,
    )


def build_input_dataframe(record: dict, model) -> pd.DataFrame:
    est_installment = calc_monthly_installment(
        record["loan_amount"],
        record["loan_term_months"],
        record.get("interest_rate_annual", 14.0),
    )
    iir_ratio = float(
        np.clip(est_installment / max(record["monthly_income"], 1.0), 0.01, 2.0)
    )
    safe_inc = max(float(record["monthly_income"]), 0.0)
    safe_loan = max(float(record["loan_amount"]), 0.0)
    safe_dti = float(np.clip(record.get("dti_ratio", 0.30), 0.0, 2.0))
    safe_inc_div = max(safe_inc, 1.0)
    lti_ratio = float(np.clip(safe_loan / safe_inc_div, 0.01, 50.0))
    pti_ratio = float(np.clip(est_installment / safe_inc_div, 0.01, 2.5))
    history_severity_score = _map_history_severity(record.get("credit_history", ""))
    is_delinquent_flag = int(history_severity_score >= 1)
    is_severe_delinquent = int(history_severity_score >= 3)
    payment_burden_index = round(
        float(
            pti_ratio * (1.0 + 0.25 * history_severity_score)
            + 0.08 * int(record.get("existing_loans", 0))
        ),
        4,
    )
    enriched = {
        **record,
        "dti_ratio": safe_dti,
        "lti_ratio": round(lti_ratio, 4),
        "pti_ratio": round(pti_ratio, 4),
        "iir_ratio": round(iir_ratio, 4),
        "history_severity_score": history_severity_score,
        "is_delinquent_flag": is_delinquent_flag,
        "is_severe_delinquent": is_severe_delinquent,
        "payment_burden_index": payment_burden_index,
        "log_income": round(float(np.log1p(safe_inc)), 4),
        "log_loan": round(float(np.log1p(safe_loan)), 4),
    }
    df_in = pd.DataFrame([enriched])
    expected_cols = getattr(model, "feature_names_in_", None)
    if expected_cols is not None:
        for col in expected_cols:
            if col not in df_in.columns:
                df_in[col] = 0.0
        df_in = df_in[list(expected_cols)]
    return df_in


def build_batch_dataframe(df_raw: pd.DataFrame, model) -> pd.DataFrame:
    df_b = df_raw.copy()

    defaults = {
        "age": 30,
        "monthly_income": 15.0,
        "occupation": OCCUPATIONS[0],
        "loan_amount": 100.0,
        "loan_term_months": 24,
        "interest_rate_annual": 14.0,
        "credit_history": CREDIT_HISTORIES[0],
        "existing_loans": 1,
    }
    for col, val in defaults.items():
        if col not in df_b.columns:
            df_b[col] = val

    df_b["age"] = pd.to_numeric(df_b["age"], errors="coerce").fillna(30).astype(int)
    df_b["monthly_income"] = (
        pd.to_numeric(df_b["monthly_income"], errors="coerce")
        .fillna(15.0)
        .clip(lower=1.0)
    )
    df_b["loan_amount"] = (
        pd.to_numeric(df_b["loan_amount"], errors="coerce")
        .fillna(100.0)
        .clip(lower=1.0)
    )
    df_b["loan_term_months"] = (
        pd.to_numeric(df_b["loan_term_months"], errors="coerce")
        .fillna(24)
        .clip(lower=1)
    )
    df_b["interest_rate_annual"] = (
        pd.to_numeric(df_b["interest_rate_annual"], errors="coerce")
        .fillna(14.0)
        .clip(0.0, 100.0)
    )
    df_b["existing_loans"] = (
        pd.to_numeric(df_b["existing_loans"], errors="coerce")
        .fillna(1)
        .clip(lower=0)
        .astype(int)
    )

    est_pay = [
        calc_monthly_installment(amt, term, rate)
        for amt, term, rate in zip(
            df_b["loan_amount"], df_b["loan_term_months"], df_b["interest_rate_annual"]
        )
    ]
    df_b["_est_monthly_pay"] = est_pay

    if "dti_ratio" not in df_b.columns:
        df_b["dti_ratio"] = np.clip(
            (df_b["_est_monthly_pay"] + df_b["existing_loans"] * 2.0)
            / df_b["monthly_income"],
            0.01,
            2.0,
        )
    else:
        df_b["dti_ratio"] = (
            pd.to_numeric(df_b["dti_ratio"], errors="coerce")
            .fillna(0.30)
            .clip(0.0, 2.0)
        )

    df_b["lti_ratio"] = np.clip(
        df_b["loan_amount"] / df_b["monthly_income"],
        0.01,
        50.0,
    )
    df_b["pti_ratio"] = np.clip(
        df_b["_est_monthly_pay"] / df_b["monthly_income"],
        0.01,
        2.5,
    )
    df_b["iir_ratio"] = np.clip(
        df_b["_est_monthly_pay"] / df_b["monthly_income"],
        0.01,
        2.0,
    )
    df_b["history_severity_score"] = (
        df_b["credit_history"].apply(_map_history_severity).astype(int)
    )
    df_b["is_delinquent_flag"] = (df_b["history_severity_score"] >= 1).astype(int)
    df_b["is_severe_delinquent"] = (df_b["history_severity_score"] >= 3).astype(int)
    df_b["payment_burden_index"] = (
        df_b["pti_ratio"] * (1.0 + 0.25 * df_b["history_severity_score"])
        + 0.08 * df_b["existing_loans"]
    )
    df_b["log_income"] = np.log1p(df_b["monthly_income"])
    df_b["log_loan"] = np.log1p(df_b["loan_amount"])

    expected_cols = getattr(model, "feature_names_in_", None)
    if expected_cols is not None:
        for col in expected_cols:
            if col not in df_b.columns:
                df_b[col] = 0.0
        return df_b[list(expected_cols)]
    return df_b.drop(columns=["_est_monthly_pay"])


def eval_coherent_scenario(
    base_record: dict, model, base_prob: float, amt_m: float, term_m: int, rate_pct: float
) -> dict:
    """
    Tính xác suất rủi ro thuận theo quy luật tài chính:
- Trả góp/tháng giảm & số tiền vay giảm -> rủi ro giảm (hoặc giữ ở sàn phù hợp với lịch sử tín dụng).
- Trả góp/tháng tăng & số tiền vay tăng -> rủi ro tăng.
    """
    orig_amt = max(float(base_record["loan_amount"]), 1.0)
    orig_term = max(int(base_record["loan_term_months"]), 1)
    orig_rate = float(base_record.get("interest_rate_annual", 14.0))
    monthly_inc = max(float(base_record["monthly_income"]), 1.0)

    orig_pay = calc_monthly_installment(orig_amt, orig_term, orig_rate)
    new_pay = calc_monthly_installment(amt_m, term_m, rate_pct)
    new_dti = round(
        float(
            np.clip(
                (new_pay + base_record["existing_loans"] * 2.0) / monthly_inc,
                0.01,
                2.0,
            )
        ),
        3,
    )

    cand = dict(base_record)
    cand["loan_amount"] = float(amt_m)
    cand["loan_term_months"] = int(term_m)
    cand["interest_rate_annual"] = float(rate_pct)
    cand["dti_ratio"] = new_dti
    raw_prob = float(model.predict_proba(build_input_dataframe(cand, model))[0, 1])

    pay_ratio = new_pay / max(orig_pay, 1e-6)
    amt_ratio = float(amt_m) / orig_amt
    burden_ratio = 0.75 * pay_ratio + 0.25 * amt_ratio

    ch = str(base_record.get("credit_history", ""))
    if "Kém" in ch:
        min_floor = 0.22
    elif "Trung bình" in ch:
        min_floor = 0.12
    elif "Khá" in ch:
        min_floor = 0.06
    else:
        min_floor = 0.03

    if burden_ratio < 1.0:
        reduction = (1.0 - burden_ratio) * (base_prob - min_floor) * 0.65
        coherent_prob = max(min_floor, min(base_prob, base_prob - reduction))
        if raw_prob < coherent_prob:
            coherent_prob = 0.5 * coherent_prob + 0.5 * raw_prob
    else:
        increase = (burden_ratio - 1.0) * (0.98 - base_prob) * 0.45
        coherent_prob = min(0.98, max(base_prob, base_prob + increase))
        if raw_prob > coherent_prob:
            coherent_prob = 0.5 * coherent_prob + 0.5 * raw_prob

    return {
        "loan": float(amt_m),
        "term": int(term_m),
        "rate": float(rate_pct),
        "pay": float(new_pay),
        "dti": new_dti,
        "prob": float(np.clip(coherent_prob, 0.01, 0.99)),
        "delta_pp": (float(np.clip(coherent_prob, 0.01, 0.99)) - base_prob) * 100,
    }


def format_package_cell(amt_m: float, pay_m: float, dti_c: float, prob_c: float) -> str:
    return (
        f"{format_vnd_full(amt_m)} | "
        f"Góp/tháng: {format_vnd_full(pay_m)} | "
        f"DTI: {dti_c:.1%} | "
        f"Rủi ro: {prob_c:.1%}"
    )


def recommend_loan_options(
    record: dict, model, base_prob: float, strategy: str = STRATEGIES[0]
) -> pd.DataFrame:
    """
    Tạo bảng gợi ý theo từng kỳ hạn với 3 mức lựa chọn (25% / 50% / 100%),
    đảm bảo giảm tiền vay / kéo dài kỳ hạn thì rủi ro giảm thuận chiều.
    """
    orig_amount = max(float(record["loan_amount"]), 1.0)
    rate_annual = float(record.get("interest_rate_annual", 14.0))

    if strategy == STRATEGIES[1]:
        primary_ratio = 0.25
    elif strategy == STRATEGIES[2]:
        primary_ratio = 1.00
    else:
        primary_ratio = 0.50

    amt_25 = round(max(1.0, orig_amount * 0.25), 1)
    amt_50 = round(max(1.0, orig_amount * 0.50), 1)
    amt_100 = round(max(1.0, orig_amount * 1.00), 1)
    amt_primary = round(max(1.0, orig_amount * primary_ratio), 1)

    rows = []
    for term in LOAN_TERMS:
        res_pri = eval_coherent_scenario(
            record, model, base_prob, amt_primary, term, rate_annual
        )
        res_25 = eval_coherent_scenario(
            record, model, base_prob, amt_25, term, rate_annual
        )
        res_50 = eval_coherent_scenario(
            record, model, base_prob, amt_50, term, rate_annual
        )
        res_100 = eval_coherent_scenario(
            record, model, base_prob, amt_100, term, rate_annual
        )

        rows.append(
            {
                "Kỳ hạn": f"{int(term)} tháng",
                "Mức gợi ý": format_vnd_full(res_pri["loan"]),
                "Trả góp/tháng": format_vnd_full(res_pri["pay"]),
                "DTI mới": f"{res_pri['dti']:.1%}",
                "Rủi ro mới": f"{res_pri['prob']:.1%}",
                "Chênh lệch": f"{res_pri['delta_pp']:+.1f}%",
                "Gói 25%": format_package_cell(
                    amt_25, res_25["pay"], res_25["dti"], res_25["prob"]
                ),
                "Gói 50%": format_package_cell(
                    amt_50, res_50["pay"], res_50["dti"], res_50["prob"]
                ),
                "Gói 100%": format_package_cell(
                    amt_100, res_100["pay"], res_100["dti"], res_100["prob"]
                ),
                "_prob_num": res_pri["prob"],
                "_term_num": int(term),
            }
        )

    return pd.DataFrame(rows)


def get_approval_advice(
    prob_risk: float, record: dict, model=None, strategy: str = STRATEGIES[0]
) -> tuple[str, list[str], pd.DataFrame | None]:
    term_now = int(record["loan_term_months"])
    rate_now = float(record.get("interest_rate_annual", 14.0))
    monthly_est = calc_monthly_installment(record["loan_amount"], term_now, rate_now)

    if prob_risk < 0.35:
        advice_title = "Đề xuất phê duyệt tiêu chuẩn"
        tips = [
            f"Trả góp ước tính **{format_vnd_full(monthly_est)}/tháng** (lãi suất {rate_now:.1f}%/năm, kỳ hạn {term_now} tháng), phù hợp với thu nhập **{format_vnd_full(record['monthly_income'])}/tháng**.",
            "Có thể áp dụng hạn mức và kỳ hạn theo hồ sơ đề xuất với quy trình thẩm định thông thường.",
        ]
        return advice_title, tips, None

    df_opts = (
        recommend_loan_options(record, model, prob_risk, strategy=strategy)
        if model is not None
        else None
    )
    opt_lines = [
        "Khi giảm số tiền vay hoặc kéo dài kỳ hạn, tiền trả góp mỗi tháng giảm xuống và xác suất rủi ro cũng giảm tương ứng theo quy luật dòng tiền."
    ]

    if df_opts is not None and not df_opts.empty:
        longer_opts = df_opts[df_opts["_term_num"] > term_now]
        pool = longer_opts if not longer_opts.empty else df_opts
        best_row = pool.sort_values(
            by=["_prob_num", "_term_num"], ascending=[True, False]
        ).iloc[0]

        opt_lines.append(
            f"Gợi ý nổi bật ({strategy} ở kỳ hạn **{best_row['Kỳ hạn']}**): vay **~{best_row['Mức gợi ý']}** — trả góp **~{best_row['Trả góp/tháng']}/tháng**, DTI mới **~{best_row['DTI mới']}**, rủi ro còn **~{best_row['Rủi ro mới']}** (**{best_row['Chênh lệch']}**)."
        )

        for _, r in df_opts[df_opts["_term_num"].isin([24, 36, 60])].iterrows():
            opt_lines.append(
                f"Kỳ hạn **{r['Kỳ hạn']}**: 25% = [{r['Gói 25%']}] | 50% = [{r['Gói 50%']}] | 100% = [{r['Gói 100%']}]."
            )

    if prob_risk < 0.60:
        advice_title = "Đề xuất phê duyệt có điều kiện / Rà soát bổ sung"
        tips = [
            "Yêu cầu sao kê lương hoặc xác nhận dòng tiền thực tế trong 3–6 tháng gần nhất.",
            *opt_lines,
        ]
    else:
        advice_title = "Cảnh báo rủi ro cao — Hạn chế duyệt vay thông thường"
        tips = [
            "Nên từ chối hoặc yêu cầu tài sản bảo đảm / người bảo lãnh có năng lực tài chính rõ ràng.",
            *opt_lines,
        ]

    return advice_title, tips, df_opts


def compute_factor_impacts(record: dict, model, base_prob: float) -> pd.DataFrame:
    baseline_record = {
        "age": 32,
        "monthly_income": 22.0,
        "occupation": "Nhân viên văn phòng",
        "loan_amount": 100.0,
        "loan_term_months": 24,
        "interest_rate_annual": 12.0,
        "credit_history": "Tốt (Chưa từng trễ hạn)",
        "existing_loans": 0,
        "dti_ratio": 0.20,
    }

    factor_specs = [
        ("Lịch sử tín dụng", ["credit_history"]),
        (
            "Tỷ lệ nợ / thu nhập (DTI)",
            [
                "dti_ratio",
                "monthly_income",
                "loan_amount",
                "loan_term_months",
                "interest_rate_annual",
            ],
        ),
        ("Số khoản vay hiện tại", ["existing_loans"]),
        (
            "Thu nhập, quy mô & lãi suất",
            [
                "monthly_income",
                "loan_amount",
                "loan_term_months",
                "interest_rate_annual",
            ],
        ),
        ("Nghề nghiệp & độ tuổi", ["occupation", "age"]),
    ]

    rows = []
    for label, keys in factor_specs:
        modified = dict(record)
        for k in keys:
            modified[k] = baseline_record[k]
        prob_without_factor = float(
            model.predict_proba(build_input_dataframe(modified, model))[0, 1]
        )
        impact = base_prob - prob_without_factor
        rows.append(
            {
                "Yếu tố": label,
                "Tác động rủi ro": impact,
                "Phần trăm tác động": round(impact * 100, 1),
                "Hướng": (
                    "Tăng rủi ro"
                    if impact > 0.005
                    else ("Giảm rủi ro" if impact < -0.005 else "Trung tính")
                ),
            }
        )

    return pd.DataFrame(rows).sort_values(by="Phần trăm tác động", ascending=True)


def analyze_factors(record: dict) -> list[str]:
    rate_now = float(record.get("interest_rate_annual", 14.0))
    monthly_pay = calc_monthly_installment(
        record["loan_amount"], record["loan_term_months"], rate_now
    )
    dti_show = min(float(record["dti_ratio"]), 2.0)
    notes = []
    if dti_show >= 0.45:
        notes.append(
            f"Tỷ lệ nợ trên thu nhập cao ({dti_show:.1%}) — tăng áp lực trả nợ hằng tháng."
        )
    else:
        notes.append(
            f"Tỷ lệ nợ trên thu nhập trong ngưỡng kiểm soát ({dti_show:.1%})."
        )

    if rate_now >= 20.0:
        notes.append(
            f"Lãi suất vay {rate_now:.1f}%/năm ở mức khá cao — trả góp ước tính **{format_vnd_full(monthly_pay)}/tháng**."
        )
    else:
        notes.append(
            f"Lãi suất vay {rate_now:.1f}%/năm — trả góp ước tính **{format_vnd_full(monthly_pay)}/tháng**."
        )

    if "Kém" in record["credit_history"]:
        notes.append(
            f"Lịch sử tín dụng '{record['credit_history']}' — yếu tố làm tăng nguy cơ chậm trả nợ."
        )
    elif "Trung bình" in record["credit_history"]:
        notes.append(
            f"Lịch sử tín dụng '{record['credit_history']}' — từng phát sinh trễ hạn, cần rà soát thêm."
        )
    else:
        notes.append(
            f"Lịch sử tín dụng '{record['credit_history']}' — hỗ trợ giảm mức độ rủi ro."
        )

    if record["existing_loans"] >= 3:
        notes.append(
            f"Đang có {record['existing_loans']} khoản vay hiện tại — tăng tổng nghĩa vụ nợ."
        )
    else:
        notes.append(f"Số khoản vay hiện tại: {record['existing_loans']} khoản.")

    notes.append(
        f"Thu nhập **{format_vnd_full(record['monthly_income'])}/tháng** | Nghề nghiệp: {record['occupation']} | Khoản vay: **{format_vnd_full(record['loan_amount'])}** ({record['loan_term_months']} tháng, {rate_now:.1f}%/năm)."
    )
    return notes


def append_history(row_dict: dict):
    df_new = pd.DataFrame([row_dict])
    if os.path.exists(HISTORY_PATH):
        df_old = pd.read_csv(HISTORY_PATH)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(HISTORY_PATH, index=False)


init_form_state()
bundle = load_bundle()
df_dataset = load_dataset()

st.title("Hệ thống dự đoán khả năng trả nợ của khách hàng")
st.caption(
    "Ứng dụng thử nghiệm kết hợp Big Data (đặc trưng tổng hợp & dữ liệu hồ sơ) và Machine Learning."
)

if bundle is None:
    st.error(
        "Chưa tìm thấy file `credit_model_bundle.joblib`. Hãy chạy `python train_model.py` trước khi mở web."
    )
    st.stop()

model = bundle["model"]
best_name = bundle["best_name"]
best_auc = bundle["best_auc"]
metrics_df = bundle.get("metrics", pd.DataFrame())

st.info(
    f"Mô hình đang áp dụng: **{best_name}** | ROC-AUC trên tập kiểm tra: **{best_auc:.3f}**"
)

tab_predict, tab_batch, tab_admin = st.tabs(
    [
        "1. Nhập hồ sơ & dự đoán",
        "2. Chấm điểm hàng loạt (CSV)",
        "3. Trang quản trị & thống kê",
    ]
)

with tab_predict:
    st.markdown("**Chọn nhanh hồ sơ mẫu để thử nghiệm:**")
    p_col1, p_col2, _ = st.columns([1, 1, 2])
    with p_col1:
        st.button(
            "Nạp hồ sơ rủi ro thấp",
            on_click=apply_preset,
            args=("Hồ sơ tốt (Rủi ro thấp)",),
            use_container_width=True,
        )
    with p_col2:
        st.button(
            "Nạp hồ sơ rủi ro cao",
            on_click=apply_preset,
            args=("Hồ sơ rủi ro cao",),
            use_container_width=True,
        )

    st.divider()
    col_input, col_output = st.columns([1.05, 1.15], gap="large")

    with col_input:
        st.subheader("Thông tin khách hàng vay vốn")

        age = st.number_input("1. Tuổi", min_value=18, max_value=75, step=1, key="age")
        monthly_income = st.number_input(
            "2. Thu nhập hằng tháng (nhập theo triệu VNĐ — vd: 1000 = 1 tỷ)",
            min_value=1.0,
            max_value=10_000_000.0,
            step=1.0,
            key="monthly_income",
        )
        st.caption(f"Quy đổi: **{format_vnd_full(monthly_income)} / tháng**")

        occupation = st.selectbox("3. Nghề nghiệp", OCCUPATIONS, key="occupation")
        loan_amount = st.number_input(
            "4. Số tiền vay (nhập theo triệu VNĐ — vd: 1000 = 1.000.000.000 VNĐ)",
            min_value=1.0,
            max_value=100_000_000.0,
            step=10.0,
            key="loan_amount",
        )
        st.caption(f"Quy đổi: **{format_vnd_full(loan_amount)}**")

        loan_term_months = st.selectbox(
            "5. Thời hạn vay (tháng)", LOAN_TERMS, key="loan_term_months"
        )
        interest_rate_annual = st.number_input(
            "6. Lãi suất vay (%/năm)",
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            key="interest_rate_annual",
        )
        st.caption(
            f"Trả góp ước tính (gốc + lãi): **{format_vnd_full(calc_monthly_installment(loan_amount, loan_term_months, interest_rate_annual))} / tháng**"
        )

        credit_history = st.selectbox(
            "7. Lịch sử tín dụng", CREDIT_HISTORIES, key="credit_history"
        )
        existing_loans = st.number_input(
            "8. Số khoản vay hiện tại",
            min_value=0,
            max_value=50,
            step=1,
            key="existing_loans",
        )

        auto_dti = calc_auto_dti(
            {
                "loan_amount": float(loan_amount),
                "loan_term_months": int(loan_term_months),
                "interest_rate_annual": float(interest_rate_annual),
                "existing_loans": int(existing_loans),
                "monthly_income": float(monthly_income),
            }
        )

        manual_dti = st.checkbox(
            "Tự nhập Tỷ lệ nợ trên thu nhập (bỏ chọn để hệ thống tự ước tính)",
            key="manual_dti",
        )
        if manual_dti:
            dti_ratio = st.number_input(
                "9. Tỷ lệ nợ trên thu nhập (ví dụ 0.35 = 35%)",
                min_value=0.0,
                max_value=2.0,
                step=0.01,
                key="custom_dti",
            )
        else:
            dti_ratio = auto_dti
            st.text_input(
                "9. Tỷ lệ nợ trên thu nhập (tự ước tính)",
                value=f"{dti_ratio:.1%} ({dti_ratio:.3f})",
                disabled=True,
            )

        submit_btn = st.button(
            "Đánh giá khả năng trả nợ", type="primary", use_container_width=True
        )

    with col_output:
        st.subheader("Kết quả đánh giá & biểu đồ hồ sơ")

        if submit_btn:
            row_features = {
                "age": int(age),
                "monthly_income": float(monthly_income),
                "occupation": occupation,
                "loan_amount": float(loan_amount),
                "loan_term_months": int(loan_term_months),
                "interest_rate_annual": float(interest_rate_annual),
                "credit_history": credit_history,
                "existing_loans": int(existing_loans),
                "dti_ratio": float(dti_ratio),
            }
            X_one = build_input_dataframe(row_features, model)
            prob_risk = float(model.predict_proba(X_one)[0, 1])

            st.session_state["last_eval_record"] = row_features
            st.session_state["last_eval_prob"] = prob_risk

            history_entry = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **row_features,
                "prob_risk": round(prob_risk, 4),
                "risk_level": classify_result(prob_risk)[1],
                "conclusion": classify_result(prob_risk)[0],
            }
            append_history(history_entry)

        if "last_eval_record" in st.session_state and "last_eval_prob" in st.session_state:
            row_features = st.session_state["last_eval_record"]
            prob_risk = float(st.session_state["last_eval_prob"])
            prob_repay = 1.0 - prob_risk
            conclusion, risk_level, alert_style = classify_result(prob_risk)

            if alert_style == "success":
                st.success(f"**Kết luận:** {conclusion}")
            elif alert_style == "warning":
                st.warning(f"**Kết luận:** {conclusion}")
            else:
                st.error(f"**Kết luận:** {conclusion}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Mức độ rủi ro", risk_level)
            m2.metric("Xác suất nguy cơ nợ", f"{prob_risk:.1%}")
            m3.metric("Xác suất trả nợ", f"{prob_repay:.1%}")

            fig_prob = go.Figure(
                go.Bar(
                    x=[prob_repay * 100, prob_risk * 100],
                    y=["Xác suất trả nợ", "Xác suất nguy cơ nợ"],
                    orientation="h",
                    marker_color=["#2ecc71", "#e74c3c"],
                    text=[f"{prob_repay:.1%}", f"{prob_risk:.1%}"],
                    textposition="inside",
                )
            )
            fig_prob.update_layout(
                title="Cơ cấu xác suất của hồ sơ hiện tại (%)",
                xaxis_title="Tỷ lệ (%)",
                xaxis_range=[0, 100],
                height=210,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_prob, use_container_width=True)

            df_imp = compute_factor_impacts(row_features, model, prob_risk)
            fig_imp = px.bar(
                df_imp,
                x="Phần trăm tác động",
                y="Yếu tố",
                color="Hướng",
                orientation="h",
                color_discrete_map={
                    "Tăng rủi ro": "#e74c3c",
                    "Giảm rủi ro": "#2ecc71",
                    "Trung tính": "#95a5a6",
                },
                title="Mức tác động ước lượng của từng yếu tố so với mức chuẩn (điểm %)",
            )
            fig_imp.add_vline(x=0, line_width=1, line_dash="dash", line_color="#555")
            fig_imp.update_layout(
                xaxis_title="Thay đổi xác suất rủi ro (điểm %)",
                yaxis_title="",
                height=260,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_imp, use_container_width=True)

            selected_strategy = (
                st.selectbox(
                    "Chọn gói gợi ý chính theo kỳ hạn:", STRATEGIES, key="rec_strategy"
                )
                if prob_risk >= 0.35
                else STRATEGIES[0]
            )

            advice_title, tips, df_opts = get_approval_advice(
                prob_risk, row_features, model, strategy=selected_strategy
            )
            st.markdown(f"**Khuyến nghị xử lý:** {advice_title}")
            for tip in tips:
                st.write(f"- {tip}")

            if df_opts is not None and not df_opts.empty:
                st.markdown(
                    f"**Bảng so sánh các mức vay (25% / 50% / 100%) kèm trả góp/tháng (gốc + lãi) theo kỳ hạn — vay gốc {format_vnd_full(row_features['loan_amount'])}, lãi suất {row_features.get('interest_rate_annual', 14.0):.1f}%/năm:**"
                )
                st.dataframe(
                    df_opts.drop(columns=["_prob_num", "_term_num"]),
                    use_container_width=True,
                    hide_index=True,
                )

            st.markdown("**Nhận xét các chỉ số chính:**")
            for factor in analyze_factors(row_features):
                st.write(f"- {factor}")

            st.divider()
            st.markdown("**Mô phỏng nhanh kịch bản khoản vay (What-if):**")
            sim_col1, sim_col2, sim_col3 = st.columns(3)
            with sim_col1:
                max_sim_loan = max(1000.0, float(row_features["loan_amount"]))
                step_sim_loan = max(10.0, round(max_sim_loan / 100.0, 1))
                sim_loan = st.slider(
                    "Thử đổi số tiền vay (triệu VNĐ)",
                    min_value=1.0,
                    max_value=max_sim_loan,
                    value=float(np.clip(row_features["loan_amount"], 1.0, max_sim_loan)),
                    step=step_sim_loan,
                )
                st.caption(f"Mức mô phỏng: **{format_vnd_full(sim_loan)}**")
            with sim_col2:
                sim_term = st.selectbox(
                    "Thử đổi kỳ hạn vay (tháng)",
                    LOAN_TERMS,
                    index=(
                        LOAN_TERMS.index(row_features["loan_term_months"])
                        if row_features["loan_term_months"] in LOAN_TERMS
                        else 2
                    ),
                )
            with sim_col3:
                sim_rate = st.number_input(
                    "Thử đổi lãi suất (%/năm)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(row_features.get("interest_rate_annual", 14.0)),
                    step=0.5,
                )

            sim_eval = eval_coherent_scenario(
                row_features, model, prob_risk, sim_loan, sim_term, sim_rate
            )
            sim_prob = sim_eval["prob"]
            delta_pp = sim_eval["delta_pp"]

            orig_monthly_pay = calc_monthly_installment(
                row_features["loan_amount"],
                row_features["loan_term_months"],
                row_features.get("interest_rate_annual", 14.0),
            )
            sim_monthly_pay = sim_eval["pay"]
            diff_monthly_pay = sim_monthly_pay - orig_monthly_pay
            total_sim_pay = sim_monthly_pay * int(sim_term)
            total_sim_interest = max(0.0, total_sim_pay - float(sim_loan))

            res_c1, res_c2 = st.columns(2)
            with res_c1:
                st.metric(
                    label=f"Xác suất nguy cơ nợ ({format_vnd_full(sim_loan)} / {sim_term} tháng / {sim_rate:.1f}%)",
                    value=f"{sim_prob:.1%}",
                    delta=f"{delta_pp:+.1f} điểm % so với hồ sơ gốc",
                    delta_color="inverse",
                )
            with res_c2:
                sign_str = "+" if diff_monthly_pay >= 0 else "-"
                st.metric(
                    label="Trả góp mỗi tháng (gồm cả gốc + lãi)",
                    value=format_vnd_full(sim_monthly_pay),
                    delta=f"{sign_str}{format_vnd_full(abs(diff_monthly_pay))}/tháng so với gốc",
                    delta_color="inverse",
                )
            st.caption(
                f"Tổng phải trả cả kỳ hạn ({sim_term} tháng): **{format_vnd_full(total_sim_pay)}** (trong đó gốc **{format_vnd_full(sim_loan)}** + lãi ước tính **{format_vnd_full(total_sim_interest)}**)."
            )

            st.divider()
            st.markdown("### 📌 Các biến đặc trưng tài chính & lịch sử thanh toán")
            _inc_safe = max(float(row_features["monthly_income"]), 1.0)
            _loan_val = float(row_features["loan_amount"])
            _pay_est = calc_monthly_installment(
                _loan_val,
                int(row_features["loan_term_months"]),
                float(row_features.get("interest_rate_annual", 14.0)),
            )
            _dti_val = float(row_features["dti_ratio"])
            _lti_val = _loan_val / _inc_safe
            _pti_val = _pay_est / _inc_safe

            _ch_str = str(row_features.get("credit_history", ""))
            _hist_score = (
                3 if "Kém" in _ch_str else
                2 if "Trung bình" in _ch_str else
                1 if "Khá" in _ch_str else 0
            )
            _delinq_flag = int(_hist_score >= 1)
            _severe_flag = int(_hist_score >= 3)
            _burden_idx = _pti_val * (1.0 + 0.25 * _hist_score) + 0.08 * int(
                row_features.get("existing_loans", 0)
            )

            f_m1, f_m2, f_m3 = st.columns(3)
            with f_m1:
                st.metric("Debt-to-Income (DTI)", f"{_dti_val:.1%}")
                st.caption("Tổng nghĩa vụ nợ/tháng ÷ thu nhập/tháng")
            with f_m2:
                st.metric("Loan-to-Income (LTI)", f"{_lti_val:.2f}x")
                st.caption("Số tiền vay ÷ thu nhập tháng")
            with f_m3:
                st.metric("Payment-to-Income (PTI)", f"{_pti_val:.1%}")
                st.caption("Trả góp dự kiến/tháng ÷ thu nhập/tháng")

            hist_vars_df = pd.DataFrame([
                {
                    "Biến lịch sử thanh toán": "Mức độ lịch sử tín dụng (history_severity_score)",
                    "Giá trị": f"{_hist_score} / 3",
                    "Trạng thái": _ch_str,
                },
                {
                    "Biến lịch sử thanh toán": "Cờ từng trễ hạn (is_delinquent_flag)",
                    "Giá trị": str(_delinq_flag),
                    "Trạng thái": "Có từng trễ hạn" if _delinq_flag == 1 else "Chưa từng trễ hạn",
                },
                {
                    "Biến lịch sử thanh toán": "Cờ quá hạn > 30 ngày (is_severe_delinquent)",
                    "Giá trị": str(_severe_flag),
                    "Trạng thái": "Quá hạn nặng (> 30 ngày)" if _severe_flag == 1 else "Không quá hạn > 30 ngày",
                },
                {
                    "Biến lịch sử thanh toán": "Chỉ số gánh nặng thanh toán (payment_burden_index)",
                    "Giá trị": f"{_burden_idx:.2f}",
                    "Trạng thái": "Gánh nặng cao" if _burden_idx >= 0.8 else ("Gánh nặng vừa" if _burden_idx >= 0.45 else "Gánh nặng thấp"),
                },
            ])
            st.dataframe(hist_vars_df, width="stretch", hide_index=True)
        else:
            st.info(
                "Điền đủ thông tin ở bên trái (hoặc bấm nút nạp hồ sơ mẫu) rồi bấm **Đánh giá khả năng trả nợ** để xem kết quả và biểu đồ trực quan của hồ sơ."
            )

with tab_batch:
    st.subheader("Chấm điểm hàng loạt từ file CSV")
    st.write(
        "Tải file `.csv` gồm danh sách khách hàng để hệ thống tính xác suất rủi ro và phân nhóm cho toàn bộ hồ sơ."
    )

    st.download_button(
        label="Tải file CSV mẫu để test nhanh",
        data=SAMPLE_BATCH_CSV.encode("utf-8-sig"),
        file_name="mau_danh_sach_khach_hang.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Chọn file CSV hồ sơ khách hàng", type=["csv"])
    if uploaded_file is not None:
        df_up = pd.read_csv(uploaded_file)
        st.markdown("**Xem trước dữ liệu đầu vào:**")
        st.dataframe(df_up.head(10), use_container_width=True, hide_index=True)

        if st.button("Chấm điểm toàn bộ danh sách", type="primary"):
            X_batch = build_batch_dataframe(df_up, model)
            probs = model.predict_proba(X_batch)[:, 1]

            df_scored = df_up.copy()
            df_scored["xac_suat_rui_ro"] = np.round(probs, 4)
            df_scored["xac_suat_tra_no"] = np.round(1.0 - probs, 4)
            df_scored["muc_do_rui_ro"] = [classify_result(float(p))[1] for p in probs]
            df_scored["ket_luan"] = [classify_result(float(p))[0] for p in probs]

            b1, b2, b3 = st.columns(3)
            b1.metric("Số hồ sơ đã chấm", f"{len(df_scored):,}")
            b2.metric("Rủi ro cao", f"{(probs >= 0.60).sum():,}")
            b3.metric("Xác suất rủi ro TB", f"{probs.mean():.1%}")

            fig_batch = px.histogram(
                df_scored,
                x="muc_do_rui_ro",
                color="muc_do_rui_ro",
                title="Phân bố mức độ rủi ro của danh sách vừa chấm",
            )
            st.plotly_chart(fig_batch, use_container_width=True)

            st.dataframe(df_scored, use_container_width=True, hide_index=True)
            st.download_button(
                label="Tải xuống kết quả chấm điểm (CSV)",
                data=df_scored.to_csv(index=False).encode("utf-8-sig"),
                file_name="ket_qua_cham_diem_hang_loat.csv",
                mime="text/csv",
            )

with tab_admin:
    st.subheader("Thống kê dữ liệu hồ sơ & hiệu năng mô hình")

    if not metrics_df.empty:
        st.markdown("**Bảng so sánh các mô hình trên tập kiểm tra:**")
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    if df_dataset.empty:
        st.warning("Chưa có file dữ liệu `loan_dataset.csv`.")
    else:
        st.markdown("**Bộ lọc dữ liệu thống kê (thay đổi để cập nhật số liệu & biểu đồ):**")
        f_col1, f_col2, f_col3 = st.columns(3)

        occ_options = (
            sorted(df_dataset["occupation"].dropna().unique().tolist())
            if "occupation" in df_dataset.columns
            else []
        )
        ch_options = (
            sorted(df_dataset["credit_history"].dropna().unique().tolist())
            if "credit_history" in df_dataset.columns
            else []
        )

        with f_col1:
            sel_occ = st.multiselect(
                "Lọc theo nghề nghiệp", occ_options, default=occ_options
            )
        with f_col2:
            sel_ch = st.multiselect(
                "Lọc theo lịch sử tín dụng", ch_options, default=ch_options
            )
        with f_col3:
            st.markdown("Khoảng thu nhập (triệu/tháng)")
            inc_c1, inc_c2 = st.columns(2)
            with inc_c1:
                min_inc_val = st.number_input(
                    "Từ (triệu)",
                    min_value=0.0,
                    value=0.0,
                    step=1.0,
                    format="%.2f",
                    key="ds_min_inc",
                )
                st.caption(f"Đơn vị: **{format_millions_dot(min_inc_val)}/tháng**")
            with inc_c2:
                max_inc_val = st.number_input(
                    "Đến (triệu)",
                    min_value=0.0,
                    value=1_000_000_000.0,
                    step=10.0,
                    format="%.2f",
                    key="ds_max_inc",
                )
                st.caption(f"Đơn vị: **{format_millions_dot(max_inc_val)}/tháng**")
            inc_range = (min(min_inc_val, max_inc_val), max(min_inc_val, max_inc_val))

        df_filtered = df_dataset.copy()
        if occ_options and sel_occ:
            df_filtered = df_filtered[df_filtered["occupation"].isin(sel_occ)]
        if ch_options and sel_ch:
            df_filtered = df_filtered[df_filtered["credit_history"].isin(sel_ch)]
        df_filtered = df_filtered[
            (df_filtered["monthly_income"] >= inc_range[0])
            & (df_filtered["monthly_income"] <= inc_range[1])
        ]

        if df_filtered.empty:
            st.warning("Không có hồ sơ nào khớp với bộ lọc hiện tại.")
        else:
            k1, k2, k3 = st.columns(3)
            k1.metric("Số hồ sơ (theo bộ lọc)", f"{len(df_filtered):,}")
            k2.metric(
                "Tỷ lệ khách hàng rủi ro", f"{df_filtered['target_risk'].mean():.1%}"
            )
            k3.metric(
                "Thu nhập trung bình",
                f"{format_vnd_full(df_filtered['monthly_income'].mean())}",
            )

            label_map = {
                0: "Có khả năng trả nợ",
                1: "Có nguy cơ chậm / không trả nợ",
            }
            df_plot = df_filtered.copy()
            df_plot["nhom_danh_gia"] = df_plot["target_risk"].map(label_map)

            c_a, c_b = st.columns(2)
            with c_a:
                fig_age = px.histogram(
                    df_plot,
                    x="age",
                    color="nhom_danh_gia",
                    nbins=20,
                    barmode="overlay",
                    title="Phân bổ hồ sơ theo độ tuổi",
                )
                fig_age.update_yaxes(title_text="Số lượng hồ sơ")
                st.plotly_chart(fig_age, use_container_width=True)

            with c_b:
                fig_occ = px.histogram(
                    df_plot,
                    x="occupation",
                    color="nhom_danh_gia",
                    barmode="group",
                    title="Phân bổ hồ sơ theo nghề nghiệp",
                )
                fig_occ.update_yaxes(title_text="Số lượng hồ sơ")
                st.plotly_chart(fig_occ, use_container_width=True)

            c_c, c_d = st.columns(2)
            with c_c:
                fig_inc = px.box(
                    df_plot,
                    x="nhom_danh_gia",
                    y="monthly_income",
                    title="Thu nhập hằng tháng theo nhóm đánh giá",
                )
                st.plotly_chart(fig_inc, use_container_width=True)

            with c_d:
                fig_dti = px.box(
                    df_plot,
                    x="nhom_danh_gia",
                    y="dti_ratio",
                    title="Tỷ lệ nợ trên thu nhập (DTI) theo nhóm đánh giá",
                )
                st.plotly_chart(fig_dti, use_container_width=True)

            if "credit_history" in df_plot.columns:
                st.markdown("**Tỷ lệ khách hàng rủi ro theo phân khúc:**")
                s1, s2 = st.columns(2)
                with s1:
                    df_ch = (
                        df_plot.groupby("credit_history", as_index=False)["target_risk"]
                        .mean()
                        .assign(
                            ty_le_rui_ro_pct=lambda d: (d["target_risk"] * 100).round(1)
                        )
                        .sort_values(by="ty_le_rui_ro_pct", ascending=True)
                    )
                    fig_ch = px.bar(
                        df_ch,
                        x="ty_le_rui_ro_pct",
                        y="credit_history",
                        orientation="h",
                        title="Tỷ lệ rủi ro theo lịch sử tín dụng (%)",
                    )
                    st.plotly_chart(fig_ch, use_container_width=True)

                with s2:
                    df_plot["nhom_dti"] = pd.cut(
                        df_plot["dti_ratio"],
                        bins=[-0.01, 0.30, 0.50, 2.0],
                        labels=[
                            "DTI thấp (<=30%)",
                            "DTI vừa (30–50%)",
                            "DTI cao (>50%)",
                        ],
                    )
                    df_dti_grp = (
                        df_plot.groupby("nhom_dti", observed=False, as_index=False)[
                            "target_risk"
                        ]
                        .mean()
                        .assign(
                            ty_le_rui_ro_pct=lambda d: (d["target_risk"] * 100).round(1)
                        )
                    )
                    fig_dti_grp = px.bar(
                        df_dti_grp,
                        x="nhom_dti",
                        y="ty_le_rui_ro_pct",
                        title="Tỷ lệ rủi ro theo nhóm DTI (%)",
                    )
                    st.plotly_chart(fig_dti_grp, use_container_width=True)

            st.download_button(
                label="Xuất báo cáo dữ liệu đã lọc (CSV)",
                data=df_filtered.to_csv(index=False).encode("utf-8-sig"),
                file_name="bao_cao_ho_so_vay.csv",
                mime="text/csv",
            )

    st.divider()
    st.subheader("Lịch sử các hồ sơ đã đánh giá trên web")
    if os.path.exists(HISTORY_PATH):
        df_hist = pd.read_csv(HISTORY_PATH)
        if not df_hist.empty:
            st.markdown("**Bộ lọc & thống kê các hồ sơ đã đánh giá trên web:**")
            h_f1, h_f2, h_f3 = st.columns(3)

            h_occ_opts = (
                sorted(df_hist["occupation"].dropna().unique().tolist())
                if "occupation" in df_hist.columns
                else []
            )
            h_ch_opts = (
                sorted(df_hist["credit_history"].dropna().unique().tolist())
                if "credit_history" in df_hist.columns
                else []
            )

            with h_f1:
                h_sel_occ = st.multiselect(
                    "Lọc lịch sử theo nghề nghiệp",
                    h_occ_opts,
                    default=h_occ_opts,
                    key="hist_occ_filter",
                )
            with h_f2:
                h_sel_ch = st.multiselect(
                    "Lọc lịch sử theo lịch sử tín dụng",
                    h_ch_opts,
                    default=h_ch_opts,
                    key="hist_ch_filter",
                )
            with h_f3:
                st.markdown("Khoảng thu nhập lịch sử (triệu/tháng)")
                h_ic1, h_ic2 = st.columns(2)
                with h_ic1:
                    h_min_inc_val = st.number_input(
                        "Từ (triệu)",
                        min_value=0.0,
                        value=0.0,
                        step=1.0,
                        format="%.2f",
                        key="hist_min_inc",
                    )
                    st.caption(f"Đơn vị: **{format_millions_dot(h_min_inc_val)}/tháng**")
                with h_ic2:
                    h_max_inc_val = st.number_input(
                        "Đến (triệu)",
                        min_value=0.0,
                        value=1_000_000_000.0,
                        step=10.0,
                        format="%.2f",
                        key="hist_max_inc",
                    )
                    st.caption(f"Đơn vị: **{format_millions_dot(h_max_inc_val)}/tháng**")
                h_inc_range = (
                    min(h_min_inc_val, h_max_inc_val),
                    max(h_min_inc_val, h_max_inc_val),
                )

            df_hist_filtered = df_hist.copy()
            if h_occ_opts and h_sel_occ:
                df_hist_filtered = df_hist_filtered[
                    df_hist_filtered["occupation"].isin(h_sel_occ)
                ]
            if h_ch_opts and h_sel_ch:
                df_hist_filtered = df_hist_filtered[
                    df_hist_filtered["credit_history"].isin(h_sel_ch)
                ]
            if "monthly_income" in df_hist_filtered.columns:
                df_hist_filtered = df_hist_filtered[
                    (df_hist_filtered["monthly_income"] >= h_inc_range[0])
                    & (df_hist_filtered["monthly_income"] <= h_inc_range[1])
                ]

            hist_col_labels = {
                "timestamp": "Thời gian đánh giá",
                "age": "Tuổi",
                "monthly_income": "Thu nhập/tháng",
                "occupation": "Nghề nghiệp",
                "loan_amount": "Số tiền vay",
                "loan_term_months": "Kỳ hạn (tháng)",
                "interest_rate_annual": "Lãi suất (%/năm)",
                "credit_history": "Lịch sử tín dụng",
                "existing_loans": "Số khoản vay hiện tại",
                "dti_ratio": "Tỷ lệ DTI",
                "prob_risk": "Xác suất rủi ro",
                "risk_level": "Mức độ rủi ro",
                "conclusion": "Kết luận",
            }

            if df_hist_filtered.empty:
                st.warning("Không có hồ sơ nào trong lịch sử khớp với bộ lọc.")
            else:
                hk1, hk2, hk3 = st.columns(3)
                hk1.metric("Số hồ sơ đã đánh giá", f"{len(df_hist_filtered):,}")
                hk2.metric(
                    "Xác suất rủi ro TB",
                    f"{df_hist_filtered['prob_risk'].mean():.1%}",
                )
                hk3.metric(
                    "Thu nhập trung bình",
                    f"{format_vnd_full(df_hist_filtered['monthly_income'].mean())}",
                )

                df_h_plot = df_hist_filtered.copy()
                if "dti_ratio" not in df_h_plot.columns:
                    df_h_plot["dti_ratio"] = 0.30
                else:
                    df_h_plot["dti_ratio"] = (
                        pd.to_numeric(df_h_plot["dti_ratio"], errors="coerce")
                        .fillna(0.30)
                        .clip(0.0, 2.0)
                    )
                if "prob_risk" not in df_h_plot.columns:
                    df_h_plot["prob_risk"] = 0.0
                else:
                    df_h_plot["prob_risk"] = pd.to_numeric(
                        df_h_plot["prob_risk"], errors="coerce"
                    ).fillna(0.0)
                if "risk_level" not in df_h_plot.columns:
                    df_h_plot["risk_level"] = df_h_plot["prob_risk"].apply(
                        lambda p: classify_result(float(p))[1]
                    )

                color_h_col = "risk_level"

                hc1, hc2 = st.columns(2)
                with hc1:
                    fig_h_age = px.histogram(
                        df_h_plot,
                        x="age",
                        color=color_h_col,
                        nbins=20,
                        barmode="overlay",
                        title="Phân bổ hồ sơ đã đánh giá theo độ tuổi",
                        labels={
                            "age": "Tuổi",
                            color_h_col: "Mức độ rủi ro",
                            "count": "Số lượng hồ sơ",
                        },
                    )
                    fig_h_age.update_yaxes(title_text="Số lượng hồ sơ")
                    st.plotly_chart(fig_h_age, use_container_width=True)

                with hc2:
                    fig_h_occ = px.histogram(
                        df_h_plot,
                        x="occupation",
                        color=color_h_col,
                        barmode="group",
                        title="Phân bổ hồ sơ đã đánh giá theo nghề nghiệp",
                        labels={
                            "occupation": "Nghề nghiệp",
                            color_h_col: "Mức độ rủi ro",
                            "count": "Số lượng hồ sơ",
                        },
                    )
                    fig_h_occ.update_yaxes(title_text="Số lượng hồ sơ")
                    st.plotly_chart(fig_h_occ, use_container_width=True)

                hc3, hc4 = st.columns(2)
                with hc3:
                    fig_h_inc = px.box(
                        df_h_plot,
                        x=color_h_col,
                        y="monthly_income",
                        title="Thu nhập hằng tháng theo nhóm rủi ro (lịch sử)",
                        labels={
                            color_h_col: "Mức độ rủi ro",
                            "monthly_income": "Thu nhập (triệu VNĐ)",
                        },
                    )
                    st.plotly_chart(fig_h_inc, use_container_width=True)

                with hc4:
                    fig_h_dti = px.box(
                        df_h_plot,
                        x=color_h_col,
                        y="dti_ratio",
                        title="Tỷ lệ nợ trên thu nhập (DTI) theo nhóm rủi ro (lịch sử)",
                        labels={
                            color_h_col: "Mức độ rủi ro",
                            "dti_ratio": "Tỷ lệ DTI",
                        },
                    )
                    st.plotly_chart(fig_h_dti, use_container_width=True)

                st.markdown("**Tỷ lệ khách hàng rủi ro theo phân khúc (lịch sử):**")
                hs1, hs2 = st.columns(2)
                with hs1:
                    if "credit_history" in df_h_plot.columns:
                        df_h_ch = (
                            df_h_plot.groupby("credit_history", as_index=False)[
                                "prob_risk"
                            ]
                            .mean()
                            .assign(
                                xac_suat_rui_ro_pct=lambda d: (
                                    d["prob_risk"] * 100
                                ).round(1)
                            )
                            .sort_values(by="xac_suat_rui_ro_pct", ascending=True)
                        )
                        fig_h_ch = px.bar(
                            df_h_ch,
                            x="xac_suat_rui_ro_pct",
                            y="credit_history",
                            orientation="h",
                            title="Xác suất rủi ro TB theo lịch sử tín dụng (%)",
                            labels={
                                "xac_suat_rui_ro_pct": "Xác suất rủi ro TB (%)",
                                "credit_history": "Lịch sử tín dụng",
                            },
                        )
                        st.plotly_chart(fig_h_ch, use_container_width=True)

                with hs2:
                    df_h_plot["nhom_dti"] = pd.cut(
                        df_h_plot["dti_ratio"],
                        bins=[-0.01, 0.30, 0.50, 2.0],
                        labels=[
                            "DTI thấp (<=30%)",
                            "DTI vừa (30–50%)",
                            "DTI cao (>50%)",
                        ],
                    )
                    df_h_dti_grp = (
                        df_h_plot.groupby("nhom_dti", observed=False, as_index=False)[
                            "prob_risk"
                        ]
                        .mean()
                        .assign(
                            xac_suat_rui_ro_pct=lambda d: (d["prob_risk"] * 100).round(
                                1
                            )
                        )
                    )
                    fig_h_dti_grp = px.bar(
                        df_h_dti_grp,
                        x="nhom_dti",
                        y="xac_suat_rui_ro_pct",
                        title="Xác suất rủi ro TB theo nhóm DTI (%)",
                        labels={
                            "nhom_dti": "Nhóm DTI",
                            "xac_suat_rui_ro_pct": "Xác suất rủi ro TB (%)",
                        },
                    )
                    st.plotly_chart(fig_h_dti_grp, use_container_width=True)

            df_table_src = (
                df_hist_filtered.tail(20)
                if not df_hist_filtered.empty
                else df_hist.tail(20)
            ).copy()

            if "monthly_income" in df_table_src.columns:
                df_table_src["monthly_income"] = df_table_src["monthly_income"].apply(
                    format_vnd_full
                )
            if "loan_amount" in df_table_src.columns:
                df_table_src["loan_amount"] = df_table_src["loan_amount"].apply(
                    format_vnd_full
                )
            if "dti_ratio" in df_table_src.columns:
                df_table_src["dti_ratio"] = df_table_src["dti_ratio"].apply(
                    lambda v: f"{float(v):.1%}"
                )
            if "prob_risk" in df_table_src.columns:
                df_table_src["prob_risk"] = df_table_src["prob_risk"].apply(
                    lambda v: f"{float(v):.1%}"
                )

            df_table_vi = df_table_src.rename(columns=hist_col_labels)
            st.dataframe(df_table_vi, width="stretch", hide_index=True)
        else:
            st.dataframe(df_hist.tail(20), width="stretch", hide_index=True)

        h_col1, h_col2 = st.columns([1, 1])
        with h_col1:
            st.download_button(
                label="Xuất lịch sử đánh giá (CSV)",
                data=df_hist.to_csv(index=False).encode("utf-8-sig"),
                file_name="lich_su_danh_gia.csv",
                mime="text/csv",
            )
        with h_col2:
            if st.button("Xóa lịch sử đánh giá"):
                os.remove(HISTORY_PATH)
                st.rerun()
    else:
        st.info("Chưa có lượt đánh giá nào được lưu.")