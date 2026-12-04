"""Streamlit page for Feature 2: Prediction History (Sophia)."""
import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.title("Prediction History")
st.caption("Every prediction made in the app is saved to SQLite. Filter past predictions below.")

# --- Filters ---
col1, col2 = st.columns(2)
risk = col1.selectbox("Risk level", ["All", "low", "medium", "high"])
limit = col2.number_input("Max rows", min_value=1, max_value=500, value=50, step=10)

use_dates = st.checkbox("Filter by date (UTC)")
params = {"limit": int(limit)}
if risk != "All":
    params["risk_level"] = risk
if use_dates:
    d1, d2 = st.columns(2)
    start = d1.date_input("Start date")
    end = d2.date_input("End date")
    params["start_date"] = start.isoformat()
    params["end_date"] = end.isoformat()

# --- Call the API ---
try:
    resp = requests.get(f"{API_URL}/history", params=params, timeout=10)
except requests.exceptions.RequestException:
    st.error("Could not reach the API. Is the FastAPI server running?")
    st.stop()

if resp.status_code != 200:
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        detail = resp.text
    st.error(f"Request failed ({resp.status_code}): {detail}")
    st.stop()

data = resp.json()
if data["count"] == 0:
    st.info("No predictions match these filters yet. Make one on the prediction page first.")
    st.stop()

df = pd.DataFrame(data["predictions"])

# --- Summary ---
m1, m2, m3 = st.columns(3)
m1.metric("Predictions shown", data["count"])
m2.metric("High risk", int((df["risk_level"] == "high").sum()))
m3.metric("Average risk score", f"{df['probability'].mean():.2f}")

st.subheader("Risk level breakdown")
counts = df["risk_level"].value_counts().reindex(["low", "medium", "high"], fill_value=0)
st.bar_chart(counts)

st.subheader("Risk score over time")
st.line_chart(df.sort_values("created_at").set_index("created_at")["probability"])

st.subheader("All predictions")
st.dataframe(df, use_container_width=True)