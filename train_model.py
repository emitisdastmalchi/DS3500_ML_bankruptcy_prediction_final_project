import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_data import ratio_cols

clean_path = "data/clean_companies.csv"
model_path = "models/model.joblib"
test_path = "data/test_set.csv"
target = "bankrupt_next_year"


def split_by_company(df, test_size=0.2, seed=42):
    """keep all years of a company in the same split so the model can't peek"""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["company_name"]))
    return df.iloc[train_idx], df.iloc[test_idx]


def build_model():
    """scale the ratios, then logistic regression weighted for the rare bankrupt class"""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )


if __name__ == "__main__":
    df = pd.read_csv(clean_path)
    train, test = split_by_company(df)

    model = build_model()
    model.fit(train[ratio_cols], train[target])

    probs = model.predict_proba(test[ratio_cols])[:, 1]
    preds = (probs >= 0.5).astype(int)

    print(f"train rows: {len(train)}, test rows: {len(test)}")
    print(f"bankrupt in test: {test[target].sum()}")
    print(classification_report(test[target], preds, digits=3))
    print(f"roc-auc: {roc_auc_score(test[target], probs):.3f}")
    print(f"pr-auc:  {average_precision_score(test[target], probs):.3f}")
    print(f"baseline pr-auc (random guessing): {test[target].mean():.3f}")

    joblib.dump(model, model_path)
    test.to_csv(test_path, index=False)
    print(f"saved model to {model_path} and test set to {test_path}")