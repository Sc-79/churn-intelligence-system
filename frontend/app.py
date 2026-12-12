import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Enterprise Customer Churn & Retention Intelligence",
    page_icon="📊",
    layout="wide"
)

# ডেমো প্রেজেন্টেশনের জন্য দুটি প্রিসেট কাস্টমার প্রোফাইল
HIGH_RISK_PRESET = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 171.0
}

LOYAL_CUSTOMER_PRESET = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 58,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 64.2,
    "TotalCharges": 3723.6
}

if "customer_profile" not in st.session_state:
    st.session_state.customer_profile = HIGH_RISK_PRESET.copy()


def check_backend_health() -> tuple[bool, str]:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=2)
        if resp.status_code == 200 and resp.json().get("model_loaded"):
            return True, "FastAPI Connected (XGBoost + SHAP Ready)"
        return False, "API Degraded (Model Not Loaded)"
    except requests.RequestException:
        return False, "Backend Offline (Start Uvicorn Server)"


def render_churn_gauge(probability: float) -> go.Figure:
    prob_pct = round(probability * 100, 1)
    color = "#e74c3c" if probability >= 0.70 else ("#f39c12" if probability >= 0.40 else "#2ecc71")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 38}},
            title={"text": "Churn Probability Score", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40], "color": "rgba(46, 204, 113, 0.2)"},
                    {"range": [40, 70], "color": "rgba(243, 156, 18, 0.2)"},
                    {"range": [70, 100], "color": "rgba(231, 76, 60, 0.2)"}
                ],
                "threshold": {
                    "line": {"color": "#2c3e50", "width": 3},
                    "thickness": 0.75,
                    "value": 50
                }
            }
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def render_shap_chart(drivers: list[dict]) -> go.Figure:
    df_shap = pd.DataFrame(drivers)
    df_shap = df_shap.iloc[::-1]  # সবচেয়ে বড় প্রভাব উপরে দেখানোর জন্য রিভার্স করা
    colors = ["#e74c3c" if val > 0 else "#2ecc71" for val in df_shap["shap_value"]]

    fig = go.Figure(
        go.Bar(
            x=df_shap["shap_value"],
            y=df_shap["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{val:+.3f}" for val in df_shap["shap_value"]],
            textposition="outside"
        )
    )
    fig.update_layout(
        title="Top 5 SHAP Feature Impacts (Red = Increases Risk, Green = Reduces Risk)",
        xaxis_title="SHAP Contribution (Log-Odds Impact)",
        yaxis_title="",
        height=300,
        margin=dict(l=20, r=40, t=45, b=30)
    )
    return fig


# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ System & Demo Controls")
    is_online, status_text = check_backend_health()
    if is_online:
        st.success(f"🟢 {status_text}")
    else:
        st.error(f"🔴 {status_text}")

    st.divider()
    st.subheader("⚡ Quick Load Customer Presets")
    if st.button("🚨 Load High-Risk Customer", use_container_width=True):
        st.session_state.customer_profile = HIGH_RISK_PRESET.copy()
        st.rerun()

    if st.button("✅ Load Loyal Customer", use_container_width=True):
        st.session_state.customer_profile = LOYAL_CUSTOMER_PRESET.copy()
        st.rerun()

    st.divider()
    st.caption("Architecture: XGBoost + SHAP XAI + FastAPI + Streamlit")


# --- Main Header ---
st.title("📊 Enterprise Customer Churn & Retention Intelligence")
st.markdown("Predict customer churn risk, inspect **SHAP Explainable AI** drivers, and generate targeted retention actions.")

col_form, col_dashboard = st.columns([1.15, 1.1], gap="large")

with col_form:
    st.subheader("1. Customer Profile & Usage Details")
    profile = st.session_state.customer_profile

    c1, c2, c3 = st.columns(3)
    gender = c1.selectbox("Gender", ["Female", "Male"], index=0 if profile["gender"] == "Female" else 1)
    senior = c2.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", index=int(profile["SeniorCitizen"]))
    tenure = c3.number_input("Tenure (Months)", min_value=0, max_value=120, value=int(profile["tenure"]), step=1)

    c4, c5 = st.columns(2)
    partner = c4.selectbox("Partner", ["Yes", "No"], index=0 if profile["Partner"] == "Yes" else 1)
    dependents = c5.selectbox("Dependents", ["Yes", "No"], index=0 if profile["Dependents"] == "Yes" else 1)

    st.markdown("**Billing & Contract Information**")
    b1, b2, b3 = st.columns(3)
    contract_opts = ["Month-to-month", "One year", "Two year"]
    contract = b1.selectbox("Contract Type", contract_opts, index=contract_opts.index(profile["Contract"]))
    monthly_charges = b2.number_input("Monthly Charges ($)", min_value=0.0, value=float(profile["MonthlyCharges"]), step=2.5)
    total_charges = b3.number_input("Total Charges ($)", min_value=0.0, value=float(profile["TotalCharges"]), step=20.0)

    b4, b5 = st.columns(2)
    pay_opts = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    payment_method = b4.selectbox("Payment Method", pay_opts, index=pay_opts.index(profile["PaymentMethod"]))
    paperless = b5.selectbox("Paperless Billing", ["Yes", "No"], index=0 if profile["PaperlessBilling"] == "Yes" else 1)

    with st.expander("Subscribed Telecom & Add-on Services", expanded=True):
        s1, s2, s3 = st.columns(3)
        inet_opts = ["Fiber optic", "DSL", "No"]
        internet = s1.selectbox("Internet Service", inet_opts, index=inet_opts.index(profile["InternetService"]))

        yn_inet = ["Yes", "No", "No internet service"]
        tech_support = s2.selectbox("Tech Support", yn_inet, index=yn_inet.index(profile["TechSupport"]))
        online_sec = s3.selectbox("Online Security", yn_inet, index=yn_inet.index(profile["OnlineSecurity"]))

        s4, s5, s6 = st.columns(3)
        online_backup = s4.selectbox("Online Backup", yn_inet, index=yn_inet.index(profile["OnlineBackup"]))
        device_prot = s5.selectbox("Device Protection", yn_inet, index=yn_inet.index(profile["DeviceProtection"]))
        streaming_tv = s6.selectbox("Streaming TV", yn_inet, index=yn_inet.index(profile["StreamingTV"]))

        s7, s8, s9 = st.columns(3)
        streaming_mov = s7.selectbox("Streaming Movies", yn_inet, index=yn_inet.index(profile["StreamingMovies"]))
        phone_srv = s8.selectbox("Phone Service", ["Yes", "No"], index=0 if profile["PhoneService"] == "Yes" else 1)
        mult_opts = ["Yes", "No", "No phone service"]
        mult_lines = s9.selectbox("Multiple Lines", mult_opts, index=mult_opts.index(profile["MultipleLines"]))

    payload = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_srv,
        "MultipleLines": mult_lines,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_prot,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_mov,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    predict_btn = st.button("🚀 Run Churn & XAI Analysis", type="primary", use_container_width=True)

with col_dashboard:
    st.subheader("2. Retention Intelligence & SHAP Explanation")
    if predict_btn:
        if not is_online:
            st.error("FastAPI সার্ভারটি চালু নেই। আগে টার্মিনালে uvicorn api.main:app চালান।")
        else:
            try:
                res = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=5)
                if res.status_code == 200:
                    data = res.json()
                    st.session_state.customer_profile = payload.copy()

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Prediction", "WILL CHURN 🚨" if data["will_churn"] else "RETAINED ✅")
                    m2.metric("Risk Tier", data["risk_tier"])
                    m3.metric("API Latency", f"{data['latency_ms']} ms")

                    st.plotly_chart(render_churn_gauge(data["churn_probability"]), use_container_width=True)
                    st.plotly_chart(render_shap_chart(data["top_shap_drivers"]), use_container_width=True)

                    st.markdown("### 🎯 Recommended Retention Actions")
                    for action in data["recommended_actions"]:
                        st.info(f"💡 {action}")
                else:
                    st.error(f"API Error ({res.status_code}): {res.text}")
            except requests.RequestException as exc:
                st.error(f"Connection Error: {exc}")
    else:
        st.info("বাম পাশের ফর্ম থেকে কাস্টমারের তথ্য দিয়ে **Run Churn & XAI Analysis** বাটনে ক্লিক করুন।")