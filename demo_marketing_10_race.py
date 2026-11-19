"""Compare three ways to spend the same campaign contact budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CONTACT_FRACTION = 0.10
RESPONSE = "RESPONSE+"
CAMPAIGNS = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]


def load_data():
    data = pd.read_csv(DATA, na_values="?")
    data = data.loc[:, ~data.columns.str.endswith("X")]
    for column in data:
        if column[0].isupper():
            data[column] = pd.to_numeric(data[column])
    return data.loc[data[RESPONSE].isin([0, 1])].reset_index(drop=True)


def response_model():
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    symbolic = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    return make_pipeline(
        make_column_transformer(
            (numeric, make_column_selector(dtype_include=np.number)),
            (symbolic, make_column_selector(dtype_exclude=np.number)),
        ),
        LogisticRegression(max_iter=1000),
    )


def evaluate(data):
    # Response is the outcome. Purchase counts, recency and tenure are
    # treated as customer history available when the contact list is made.
    features = data.drop(
        columns=[RESPONSE, "Z_COSTCONTACT", "Z_REVENUE", "COMPLAIN-",
                 "MNTREGULARPRODS", "ACCEPTEDCMPOVERALL", *CAMPAIGNS]
    )
    past_accepts = data[CAMPAIGNS].sum(axis=1, min_count=len(CAMPAIGNS))
    features["PastAccepts"] = past_accepts
    outcomes = data[RESPONSE].astype(int)
    # Keep identical model inputs together even when their responses differ.
    groups = pd.util.hash_pandas_object(features, index=False)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    selections = {name: [] for name in ("Richest", "Spend and past yeses", "Model")}

    for train, test in folds.split(features, outcomes, groups):
        model = response_model().fit(features.iloc[train], outcomes.iloc[train])
        board = pd.DataFrame(index=test)
        board["Richest"] = data.loc[test, "INCOME"]
        # Equal weight on percentile ranks makes dollars and yeses comparable.
        board["Spend and past yeses"] = (
            data.loc[test, "MNTTOTAL"].rank(pct=True, na_option="bottom")
            + past_accepts.loc[test].rank(pct=True, na_option="bottom")
        )
        board["Model"] = model.predict_proba(features.iloc[test])[:, 1]
        # Break ties the same way for each rule, independently of response.
        board["Tie"] = np.random.default_rng(42).random(len(board))
        budget = max(1, round(CONTACT_FRACTION * len(test)))
        for name, selected in selections.items():
            top = board.sort_values([name, "Tie"], ascending=[False, True]).head(budget)
            selected.extend(top.index)

    return {name: data.loc[indices] for name, indices in selections.items()}


def print_comparison(model_rows, baseline_rows):
    count = len(model_rows)
    model_yes = int(model_rows[RESPONSE].sum())
    baseline_yes = int(baseline_rows[RESPONSE].sum())
    change = model_yes - baseline_yes
    if change:
        direction = "more" if change > 0 else "fewer"
        verdict = f"{'Yes' if change > 0 else 'No'}. The model found {abs(change)} {direction} responders."
    else:
        verdict = "The two rules tied on responses."
    print(verdict)
    print(f"  Model: {model_yes} of {count} responded ({model_yes / count:.1%}).")
    print(f"  Baseline: {baseline_yes} of {count} responded ({baseline_yes / count:.1%}).")


def main():
    data = load_data()
    selections = evaluate(data)
    model_rows = selections["Model"]
    richest = selections["Richest"]
    print(f"Campaign backtest on {len(data):,} customer records")
    print(f"Assumed budget: about {CONTACT_FRACTION:.0%} of customers at equal cost per contact.")
    print("Each rule gets the same number of contacts. The model scores each")
    print("customer on a test list whose records were held out of training.")

    print("\n1. Is this better than contacting the richest customers?")
    print_comparison(model_rows, richest)
    print(f"  Average recorded spending: {model_rows['MNTTOTAL'].mean():,.0f} for the")
    print(f"  model list versus {richest['MNTTOTAL'].mean():,.0f} for the richest list.")
    print(f"  Average time as a customer: {model_rows['CUSTOMER_DAYS+'].mean():,.0f} days")
    print(f"  for the model list versus {richest['CUSTOMER_DAYS+'].mean():,.0f} for the richest list.")

    print("\n2. Does it find more responders than spending and past yeses?")
    print("  The current rule gives equal weight to ranks for spending and past yeses.")
    print_comparison(model_rows, selections["Spend and past yeses"])

    print("\nThese figures use recorded campaign responses and assume the customer")
    print("history was available before outreach. Spending and tenure describe past")
    print("behavior. Future purchases, retention, and extra sales caused by outreach")
    print("would need follow-up data or a campaign test.")


if __name__ == "__main__":
    main()
