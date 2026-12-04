import requests
import streamlit as st

api_url = "http://127.0.0.1:8000"

# label, default (dataset median)
fields = {
    "debt_to_equity": ("Debt / Equity", 0.75),
    "liabilities_to_assets": ("Total Liabilities / Total Assets", 0.51),
    "current_ratio": ("Current Ratio", 1.90),
    "working_capital_to_assets": ("Working Capital / Total Assets", 0.21),
    "roa": ("Return on Assets (ROA)", 0.02),
    "ebit_to_assets": ("EBIT / Total Assets", 0.05),
    "retained_earnings_to_assets": ("Retained Earnings / Total Assets", -0.02),
    "market_value_to_liabilities": ("Market Value / Total Liabilities", 2.27),
    "sales_to_assets": ("Sales / Total Assets", 0.89),
}

st.title("Bankruptcy Risk Predictor")
st.caption("enter a company's financial ratios to estimate its risk of bankruptcy within the next year")

payload = {}
col1, col2 = st.columns(2)
for i, (key, (label, default)) in enumerate(fields.items()):
    with (col1 if i % 2 == 0 else col2):
        payload[key] = st.number_input(label, value=default, format="%.2f")

if st.button("Predict"):
    try:
        r = requests.post(f"{api_url}/predict", json=payload, timeout=10)
        r.raise_for_status()
        result = r.json()
        st.metric("Bankruptcy risk score", f"{result['probability']:.0%}")
        st.write(f"Risk level: **{result['risk_level']}**")
    except requests.RequestException as e:
        st.error(f"API error: {e}")