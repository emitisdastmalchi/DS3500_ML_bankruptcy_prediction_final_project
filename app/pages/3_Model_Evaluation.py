"""Streamlit page for Feature 3: Model Evaluation (Risha)."""
import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

model_names = {
    "never_bankrupt": "Never bankrupt (baseline)",
    "altman_z": "Altman Z-score (baseline)",
    "logistic_regression": "Logistic regression (Feature 1)",
    "random_forest": "Random forest",
}
metric_labels = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}


def fetch(path):
    """GET from the API. On any problem, show a friendly error and stop the page."""
    try:
        resp = requests.get(f"{API_URL}{path}", timeout=30)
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
    return resp.json()


st.title("Model Evaluation")
st.caption("How accurate is the model, and why does it predict what it does?")

results = fetch("/model/metrics")
info, models = results["test_set"], results["models"]

# --- Test set summary ---
c1, c2, c3 = st.columns(3)
c1.metric("Test companies", f"{info['companies']:,}")
c2.metric("Test rows", f"{info['rows']:,}")
c3.metric("Bankruptcies in test set", f"{info['bankrupt']:,} ({info['base_rate']:.1%})")
st.caption(
    "Every model is scored on companies it never trained on. "
    f"Predictions use a cutoff of {info['threshold']}; the Altman Z-score flags companies below {info['altman_cutoff']}."
)

# --- Comparison table and chart ---
st.subheader("Model comparison")
rows = {
    model_names[key]: {label: m[metric] for metric, label in metric_labels.items()}
    for key, m in models.items()
}
table = pd.DataFrame(rows).T.astype(float).round(3)
st.dataframe(table, use_container_width=True)
st.caption(
    "Accuracy is misleading here: predicting that nothing ever goes bankrupt is almost always right "
    "but catches zero bankruptcies. Recall and PR-AUC show how well a model finds the rare failures."
)

chosen_metric = st.selectbox("Compare models on", list(metric_labels.values()), index=2)
st.bar_chart(table[chosen_metric])

# --- Confusion matrix ---
st.subheader("Confusion matrix")
choice = st.selectbox("Model", list(model_names), format_func=model_names.get, index=3)
cm = models[choice]["confusion_matrix"]
cm_table = pd.DataFrame(
    [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
    index=["Actually alive", "Actually bankrupt"],
    columns=["Predicted alive", "Predicted bankrupt"],
)
st.dataframe(cm_table, use_container_width=True)
st.write(
    f"Caught **{cm['tp']:,}** of **{cm['tp'] + cm['fn']:,}** bankruptcies, "
    f"and raised **{cm['fp']:,}** false alarms on healthy company-years."
)

# --- Feature importance ---
st.subheader("Why does the model predict what it does?")
explain = fetch("/explain")

ml_models = ["random_forest", "logistic_regression"]
which = st.radio("Model", ml_models, format_func=model_names.get, horizontal=True)
importance = pd.DataFrame(explain["importance"][which]).set_index("feature")
st.bar_chart(importance["importance"])
st.caption(
    "Importance = how much the model's PR-AUC drops when that ratio is shuffled. "
    "A bigger drop means the model relies on it more."
)

st.markdown("**Logistic regression: direction of each ratio**")
coefs = pd.DataFrame(explain["coefficients"]).set_index("feature")
coefs["coefficient"] = coefs["coefficient"].round(3)
st.dataframe(coefs, use_container_width=True)

with st.expander("Limitations"):
    st.markdown(
        "- One train/test split, so results would shift somewhat with a different split.\n"
        "- Very few bankruptcies in the test set, so precision and PR-AUC are noisy.\n"
        "- Scores are relative risk, not true probabilities (balanced class weights inflate them).\n"
        "- Ratios are correlated, so permutation importance can split credit between similar ratios.\n"
        "- The Altman Z-score was designed in 1968 for manufacturers, so it is only a rough baseline."
    )
