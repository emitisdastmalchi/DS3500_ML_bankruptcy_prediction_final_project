import requests
import streamlit as st

api_url = "http://127.0.0.1:8000"

st.title("Bankruptcy Risk Predictor")

debt_to_equity = st.number_input("Debt / Equity", value=1.0)
current_ratio = st.number_input("Current Ratio", value=1.5, min_value=0.0)
roa = st.number_input("Return on Assets (ROA)", value=0.05)
interest_coverage = st.number_input("Interest Coverage", value=3.0)

if st.button("Predict"):
    payload = {
        "debt_to_equity": debt_to_equity,
        "current_ratio": current_ratio,
        "roa": roa,
        "interest_coverage": interest_coverage,
    }
    try:
        r = requests.post(f"{api_url}/predict", json=payload, timeout=10)
        r.raise_for_status()
        result = r.json()
        st.metric("Bankruptcy probability", f"{result['probability']:.0%}")
        st.write(f"Risk level: **{result['risk_level']}**")
    except requests.RequestException as e:
        st.error(f"API error: {e}")