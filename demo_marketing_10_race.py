"""Compare three ways to allocate a fixed campaign contact budget."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
PAST_CAMPAIGNS = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
CONTACT_FRACTION = 0.20


def compare(outcomes, challenger, baseline, question):
    """Report the difference at the same contact budget."""
    model_hits = int(outcomes.loc[challenger].sum())
    baseline_hits = int(outcomes.loc[baseline].sum())
    budget = len(challenger)
    difference = model_hits - baseline_hits
    if difference > 0:
        verdict = f"Yes. The model found {difference} more responders."
    elif difference < 0:
        verdict = f"No. The model found {-difference} fewer responders."
    else:
        verdict = "They tied on responders."
    print(f"\n{question}")
    print(
        f"{verdict} Model: {model_hits}/{budget} ({model_hits / budget:.1%}). "
        f"Your rule: {baseline_hits}/{budget} ({baseline_hits / budget:.1%})."
    )


def main():
    raw = pd.read_csv(DATA, na_values="?").dropna(subset=[RESPONSE])
    customers = raw.drop_duplicates().reset_index(drop=True)
    outcomes = customers[RESPONSE].astype(int)

    # Use the headers to identify numeric fields and honor the ignore suffix.
    # Keep the five prior campaign flags and total spend, dropping their
    # redundant summaries or components along with constant fields.
    excluded = {RESPONSE, "ACCEPTEDCMPOVERALL", "MNTREGULARPRODS"}
    features = customers[
        [
            name for name in customers
            if name[0].isupper()
            and not name.endswith("X")
            and name not in excluded
            and (not name.startswith("MNT") or name == "MNTTOTAL")
            and customers[name].nunique() > 1
        ]
    ]

    # Keep identical predictor profiles together, even if outcomes differ.
    groups = pd.util.hash_pandas_object(features, index=False)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    train, test = next(splitter.split(features, outcomes, groups))
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(features.iloc[train], outcomes.iloc[train])

    holdout = customers.iloc[test]
    budget = max(1, int(len(holdout) * CONTACT_FRACTION))
    scores = pd.Series(
        model.predict_proba(features.iloc[test])[:, 1], index=holdout.index
    )
    model_list = scores.nlargest(budget).index
    richest = holdout["INCOME"].fillna(float("-inf")).nlargest(budget).index

    # Percentile ranks give spend and past yeses equal weight despite using
    # different units. Ties in any final ranking follow the source row order.
    spend_rank = holdout["MNTTOTAL"].rank(pct=True, na_option="bottom")
    yeses = holdout[PAST_CAMPAIGNS].sum(axis=1, min_count=len(PAST_CAMPAIGNS))
    yes_rank = yeses.rank(pct=True, na_option="bottom")
    current_rule = (spend_rank + yes_rank).nlargest(budget).index

    print("Campaign targeting for Sam")
    print(
        f"Assumed budget: contact {budget} of {len(holdout)} held-out records "
        f"(about {CONTACT_FRACTION:.0%}) under each rule."
    )
    print(
        f"The response model trained on {len(train)} other records. "
        f"We counted exact duplicate rows once ({len(raw) - len(customers)} removed)."
    )
    compare(outcomes, model_list, richest, "Is the model better than calling the richest?")
    compare(
        outcomes, model_list, current_rule,
        "Does the model beat ranking by past spending and campaign yeses?",
    )
    print("\nThe second rule gives equal weight to spending rank and past yeses rank.")
    print(
        "These results measure recorded campaign yeses. The file does not show "
        "who bought afterward, who stayed, or how many yeses the contact itself caused."
    )


if __name__ == "__main__":
    main()
