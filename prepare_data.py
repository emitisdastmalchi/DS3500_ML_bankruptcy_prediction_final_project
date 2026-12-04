import numpy as np
import pandas as pd

raw_path = "data/american_bankruptcy.csv"
clean_path = "data/clean_companies.csv"

ratio_cols = [
    "debt_to_equity",
    "liabilities_to_assets",
    "current_ratio",
    "working_capital_to_assets",
    "roa",
    "ebit_to_assets",
    "retained_earnings_to_assets",
    "market_value_to_liabilities",
    "sales_to_assets",
]


def compute_ratios(df):
    """turn raw financials (X1-X18) into ratios"""
    out = df[["company_name", "year"]].copy()
    out["debt_to_equity"] = df["X17"] / (df["X10"] - df["X17"])
    out["liabilities_to_assets"] = df["X17"] / df["X10"]
    out["current_ratio"] = df["X1"] / df["X14"]
    out["working_capital_to_assets"] = (df["X1"] - df["X14"]) / df["X10"]
    out["roa"] = df["X6"] / df["X10"]
    out["ebit_to_assets"] = df["X12"] / df["X10"]
    out["retained_earnings_to_assets"] = df["X15"] / df["X10"]
    out["market_value_to_liabilities"] = df["X8"] / df["X17"]
    out["sales_to_assets"] = df["X9"] / df["X10"]
    return out


def add_target(df, raw):
    """1 = company failed and this is its last year in the data, else 0"""
    failed = raw["status_label"] == "failed"
    last_year = raw.groupby("company_name")["year"].transform("max")
    df["bankrupt_next_year"] = (failed & (raw["year"] == last_year)).astype(int)
    return df


def clean(df):
    """remove infinities/missing values and clip extreme ratios"""
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=ratio_cols)
    for col in ratio_cols:
        low, high = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(low, high)
    return df


if __name__ == "__main__":
    raw = pd.read_csv(raw_path)
    print("raw shape:", raw.shape)
    print(raw["status_label"].value_counts())

    df = compute_ratios(raw)
    df = add_target(df, raw)
    df = clean(df)

    print("clean shape:", df.shape)
    print(df["bankrupt_next_year"].value_counts())
    print(df[ratio_cols].describe().T[["min", "50%", "max"]])

    df.to_csv(clean_path, index=False)
    print(f"saved to {clean_path}")