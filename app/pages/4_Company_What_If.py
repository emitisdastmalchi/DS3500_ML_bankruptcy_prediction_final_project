"""Streamlit page for Feature 4: Company Lookup and What-If Simulator (Joshua)."""
import inspect
import math
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

# set API_URL to use a different port, e.g. API_URL=http://127.0.0.1:8001 streamlit run ...
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

# label, dataset median, typical slider range (about the 5th-95th percentile of the data)
RATIOS = {
    "current_ratio": ("Current ratio", 1.90, (0.0, 10.0)),
    "market_value_to_liabilities": ("Market value / total liabilities", 2.27, (0.0, 30.0)),
    "roa": ("Return on assets (ROA)", 0.02, (-1.5, 0.5)),
    "debt_to_equity": ("Debt / equity", 0.75, (-3.0, 6.0)),
    "liabilities_to_assets": ("Total liabilities / total assets", 0.51, (0.0, 2.0)),
    "working_capital_to_assets": ("Working capital / total assets", 0.21, (-1.0, 1.0)),
    "ebit_to_assets": ("EBIT / total assets", 0.05, (-1.5, 0.5)),
    "retained_earnings_to_assets": ("Retained earnings / total assets", -0.02, (-15.0, 1.0)),
    "sales_to_assets": ("Sales / total assets", 0.89, (0.0, 3.0)),
}
MAIN_RATIOS = ["current_ratio", "market_value_to_liabilities", "roa", "debt_to_equity"]
SEARCH_MAX_CHARS = 50  # the API rejects longer searches
RISK_BADGES = {
    "low": ("Low risk", ":material/check_circle:", "green"),
    "medium": ("Medium risk", ":material/warning:", "orange"),
    "high": ("High risk", ":material/error:", "red"),
}


def call(method, path, **kwargs):
    """Call the API. On any problem, show a friendly error and stop the page."""
    try:
        resp = requests.request(method, f"{API_URL}{path}", timeout=30, **kwargs)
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


def risk_badge(level):
    label, icon, color = RISK_BADGES[level]
    if hasattr(st, "badge"):
        st.badge(label, icon=icon, color=color)
    else:  # st.badge needs Streamlit 1.44+
        st.markdown(f":{color}[{icon} {label}]")


# Streamlit 1.51 replaced use_container_width=True with width="stretch"; support both.
if "width" in inspect.signature(st.altair_chart).parameters:
    FULL_WIDTH = {"width": "stretch"}
else:
    FULL_WIDTH = {"use_container_width": True}


def is_dark_theme():
    theme = getattr(getattr(st, "context", None), "theme", None)  # st.context.theme needs Streamlit 1.46+
    return getattr(theme, "type", None) == "dark"


def slider_range(value, typical):
    """The typical range, widened if needed so the company's own value fits."""
    low, high = typical
    return min(low, math.floor(value)), max(high, math.ceil(value))


def risk_chart(years, whatif=None):
    """Risk score for every year, with the risk-level cutoffs and (optionally) the what-if score."""
    dark = is_dark_theme()
    blue, orange = ("#338ced", "#e76624") if dark else ("#257de0", "#f47230")
    surface, ink, ink2 = ("#191919", "#efefef", "#9c9c9c") if dark else ("#ffffff", "#191919", "#666666")

    data = years[["year", "probability", "risk_level", "bankrupt_next_year"]].copy()
    data["series"] = "Actual score"
    data["outcome"] = data["bankrupt_next_year"].map({True: "Went bankrupt the next year", False: "-"})

    series = ["Actual score"] + (["What-if score"] if whatif else [])
    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=series, range=[blue, orange][: len(series)]),
        legend=alt.Legend(title=None, orient="top") if whatif else None,  # one series needs no legend
    )
    first, last = int(data["year"].min()), int(data["year"].max())
    x = alt.X(
        "year:Q",
        title="Year",
        scale=alt.Scale(domain=[first - 0.5, last + 0.5], nice=False),
        axis=alt.Axis(format="d", tickMinStep=1),
    )
    y = alt.Y("probability:Q", title="Risk score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"))

    cutoffs = pd.DataFrame({"probability": [0.4, 0.7], "label": ["Medium risk from 40%", "High risk from 70%"]})
    cutoff_lines = alt.Chart(cutoffs).mark_rule(strokeDash=[4, 4], strokeWidth=1, color=ink2).encode(y=y)
    cutoff_labels = (
        alt.Chart(cutoffs)
        .mark_text(align="left", baseline="bottom", dx=4, dy=-3, fontSize=11, color=ink2)
        .encode(x=alt.value(0), y=y, text="label:N")
    )

    base = alt.Chart(data).encode(x=x, y=y, color=color)
    line = base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round")
    points = base.mark_circle(size=70, opacity=1, stroke=surface, strokeWidth=2)
    hover = base.mark_circle(size=500, opacity=0.001).encode(  # bigger, invisible hit target for the tooltip
        tooltip=[
            alt.Tooltip("year:Q", title="Year", format="d"),
            alt.Tooltip("probability:Q", title="Risk score", format=".0%"),
            alt.Tooltip("risk_level:N", title="Risk level"),
            alt.Tooltip("outcome:N", title="Outcome"),
        ]
    )
    layers = [cutoff_lines, cutoff_labels, line, points]

    if whatif:
        w = pd.DataFrame([{
            "year": whatif["year"],
            "probability": whatif["adjusted"]["probability"],
            "original": whatif["original"]["probability"],
            "series": "What-if score",
            "label": f"What-if {whatif['adjusted']['probability']:.0%}",
        }])
        # put the label past the end of the what-if segment (away from the line), inside the plot
        adjusted_p, original_p = whatif["adjusted"]["probability"], whatif["original"]["probability"]
        below = (adjusted_p <= original_p or adjusted_p > 0.9) and adjusted_p >= 0.1
        at_right_edge = whatif["year"] == last
        wbase = alt.Chart(w).encode(x=x, y=y)
        layers += [
            wbase.mark_rule(strokeWidth=2, color=orange).encode(y2="original:Q"),
            wbase.mark_circle(size=90, opacity=1, stroke=surface, strokeWidth=2).encode(color=color),
            wbase.mark_text(
                align="right" if at_right_edge else "center",
                baseline="top" if below else "bottom",
                dx=6 if at_right_edge else 0,
                dy=9 if below else -9,
                fontSize=12,
                fontWeight="bold",
                color=ink,
            ).encode(text="label:N"),
        ]

    return alt.layer(*layers, hover).properties(height=300)


st.title("Company What-If Simulator")
st.caption(
    "Look up a company from the dataset, see how its bankruptcy risk changed over the years, "
    "then change its ratios to see what would have moved the risk."
)

# --- 1. Find a company ---
c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
search = c1.text_input(
    "Search company", placeholder="e.g. C_7064 (company names are anonymized)", max_chars=SEARCH_MAX_CHARS
)
bankrupt_only = c2.checkbox("Only companies that went bankrupt")

params = {"search": search.strip()[:SEARCH_MAX_CHARS] or None, "bankrupt_only": bankrupt_only, "limit": 200}
found = call("GET", "/companies", params=params)
if found["count"] == 0:
    st.info("No companies match. Try a different search, for example C_12.")
    st.stop()

companies = {c["company_name"]: c for c in found["companies"]}


def company_label(name):
    c = companies[name]
    outcome = " - went bankrupt" if c["went_bankrupt"] else ""
    return f"{name} ({c['first_year']}-{c['last_year']}){outcome}"


name = st.selectbox("Company", list(companies), format_func=company_label)
if found["count"] == params["limit"]:
    st.caption(f"Showing the first {params['limit']} matches. Type more of the name to narrow the list.")

company = call("GET", f"/companies/{requests.utils.quote(name, safe='')}")
years = pd.DataFrame(company["years"])
first_year, last_year = int(years["year"].min()), int(years["year"].max())
latest = years.iloc[-1]

m1, m2, m3 = st.columns(3)
m1.metric("Years of data", f"{first_year}-{last_year}" if first_year != last_year else str(first_year))
m2.metric(f"Outcome after {last_year}", "Bankrupt" if company["went_bankrupt"] else "Not bankrupt")
with m3:
    st.metric(f"Risk score in {last_year}", f"{latest['probability']:.0%}")
    risk_badge(latest["risk_level"])

# --- 2. Risk over time (drawn after the what-if below, so it can show the what-if score) ---
st.subheader("Risk score over time")
chart_slot = st.container()

# --- 3. What-if ---
st.subheader("What if the ratios had been different?")

year_options = years["year"].tolist()[::-1]  # newest first


def year_label(y):
    if company["went_bankrupt"] and y == last_year:
        return f"{y} (last year before bankruptcy)"
    return str(y)


year = st.selectbox("Start from the company's ratios in", year_options, format_func=year_label)
actual = years[years["year"] == year].iloc[0]

if "reset_count" not in st.session_state:
    st.session_state.reset_count = 0


def reset_sliders():
    st.session_state.reset_count += 1  # new widget keys, so every slider goes back to the actual value


def ratio_slider(col):
    label, median, typical = RATIOS[col]
    start = round(float(actual[col]), 2)
    low, high = slider_range(start, typical)
    return st.slider(
        label,
        min_value=float(low),
        max_value=float(high),
        value=start,
        step=0.01,
        format="%.2f",
        help=f"Actual value in {year}: {start:.2f}. Dataset median: {median:.2f}.",
        key=f"{name}-{year}-{col}-{st.session_state.reset_count}",
    )


values = {}
left, right = st.columns(2)
for i, col in enumerate(MAIN_RATIOS):
    with left if i % 2 == 0 else right:
        values[col] = ratio_slider(col)
with st.expander("Other ratios"):
    left, right = st.columns(2)
    others = [c for c in RATIOS if c not in MAIN_RATIOS]
    for i, col in enumerate(others):
        with left if i % 2 == 0 else right:
            values[col] = ratio_slider(col)

st.button("Reset to actual values", icon=":material/restart_alt:", on_click=reset_sliders)

# only send the ratios the user actually moved; the API keeps the exact values for the rest
changes = {col: v for col, v in values.items() if abs(v - round(float(actual[col]), 2)) > 1e-9}
result = call("POST", f"/companies/{requests.utils.quote(name, safe='')}/whatif", json={"year": int(year), "changes": changes})
original, adjusted = result["original"], result["adjusted"]

r1, r2 = st.columns(2)
with r1:
    st.metric(f"Actual risk score ({year})", f"{original['probability']:.0%}")
    risk_badge(original["risk_level"])
with r2:
    st.metric(
        "What-if risk score",
        f"{adjusted['probability']:.0%}",
        delta=f"{result['change'] * 100:+.1f} points" if changes else None,
        delta_color="inverse",  # lower risk is good, so show a drop in green
    )
    risk_badge(adjusted["risk_level"])

if not changes:
    st.info("Move a slider to see how the risk score would change.")
else:
    if adjusted["risk_level"] != original["risk_level"]:
        st.write(f"The risk level changes from **{original['risk_level']}** to **{adjusted['risk_level']}**.")
    changed = pd.DataFrame(
        [
            {"Ratio": RATIOS[col][0], "Actual": result["original_ratios"][col], "What-if": value}
            for col, value in changes.items()
        ]
    )
    st.dataframe(changed, hide_index=True, column_config={
        "Actual": st.column_config.NumberColumn(format="%.2f"),
        "What-if": st.column_config.NumberColumn(format="%.2f"),
    })

    st.caption("What-if scores are not saved. Save this one to see it on the Prediction History page.")
    if st.button("Save this scenario to Prediction History", icon=":material/save:"):
        saved = call("POST", "/predict", json=result["adjusted_ratios"])
        st.success(f"Saved: risk score {saved['probability']:.0%} ({saved['risk_level']}).")

with chart_slot:
    st.altair_chart(risk_chart(years, result if changes else None), **FULL_WIDTH)
    if company["went_bankrupt"]:
        st.caption(f"{name} went bankrupt after its {last_year} filing. Dashed lines mark the risk-level cutoffs.")
    else:
        st.caption("Dashed lines mark the risk-level cutoffs.")
    with st.expander("Show the data"):
        table = years[["year", "probability", "risk_level", "bankrupt_next_year", *RATIOS]].rename(
            columns={
                "year": "Year",
                "probability": "Risk score",
                "risk_level": "Risk level",
                "bankrupt_next_year": "Bankrupt next year",
                **{c: RATIOS[c][0] for c in RATIOS},
            }
        )
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "Year": st.column_config.NumberColumn(format="%d"),
                "Risk score": st.column_config.NumberColumn(format="percent"),
                **{RATIOS[c][0]: st.column_config.NumberColumn(format="%.2f") for c in RATIOS},
            },
        )

with st.expander("Limitations"):
    st.markdown(
        "- In real life the ratios move together (taking on debt changes debt/equity *and* liabilities/assets), "
        "but each slider here changes one ratio on its own.\n"
        "- The model is a logistic regression, so each slider moves the risk in one direction only. "
        "Two directions look backwards: higher **debt/equity** slightly *lowers* the score (negative equity, "
        "the real red flag, gives a negative debt/equity), and higher **working capital / assets** raises it "
        "because it overlaps with the current ratio.\n"
        "- The score is a relative risk score, not a true probability: a typical company scores around 47%.\n"
        "- Company names are anonymized in the dataset, and it covers US public companies from 1999 to 2018 only."
    )
