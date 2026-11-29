"""Compare three ways to fill the same campaign contact list."""

from math import ceil
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CONTACT_SHARE = 0.10
SEED = 42


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[
        :, [name for name in customers.columns if not name.endswith("X")]
    ]
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    return customers.dropna(subset=[RESPONSE])


def fit_response_model(training, features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    prepare = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000))
    return model.fit(training[features], training[RESPONSE])


def count_responders(scores, outcomes, budget, tie_order):
    # All three rules use the same outcome-blind ordering to break ties.
    ranked = scores.reindex(tie_order).sort_values(
        ascending=False, kind="stable", na_position="last"
    )
    return int(outcomes.loc[ranked.head(budget).index].sum())


def print_answer(question, model_count, baseline_count, budget):
    difference = model_count - baseline_count
    if difference:
        direction = "more" if difference > 0 else "fewer"
        result = f"{abs(difference)} {direction} recorded responders"
    else:
        result = "the same number of recorded responders"
    answer = "Yes" if difference > 0 else "No"
    print(f"{question}\n  {answer} in this test. The model found {result} "
          f"({model_count} vs {baseline_count} out of {budget} contacts).")


def main():
    customers = load_customers()
    training, held_out = train_test_split(
        customers, test_size=0.30, stratify=customers[RESPONSE], random_state=SEED
    )
    # Use the individual past-campaign flags and leave the aggregate out of
    # the model. The baseline also uses only the five explicitly past flags.
    past_campaigns = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
    features = [
        name for name in customers.columns
        if name not in {RESPONSE, "ACCEPTEDCMPOVERALL", "Z_COSTCONTACT", "Z_REVENUE"}
    ]
    model = fit_response_model(training, features)
    model_scores = pd.Series(
        model.predict_proba(held_out[features])[:, 1], index=held_out.index
    )
    past_acceptances = held_out[past_campaigns].sum(axis=1, min_count=len(past_campaigns))
    current_scores = (
        held_out["MNTTOTAL"].rank(pct=True, na_option="bottom")
        + past_acceptances.rank(pct=True, na_option="bottom")
    )

    outcomes = held_out[RESPONSE]
    budget = ceil(CONTACT_SHARE * len(held_out))
    tie_order = held_out.sample(frac=1, random_state=SEED).index
    model_count = count_responders(model_scores, outcomes, budget, tie_order)
    income_count = count_responders(held_out["INCOME"], outcomes, budget, tie_order)
    current_count = count_responders(current_scores, outcomes, budget, tie_order)

    print(f"Each rule gets {budget} contacts out of {len(held_out)} customers "
          "set aside for testing (about 10%).")
    print("The current rule gives equal weight to a customer's spending rank "
          "and their rank by number of past campaign acceptances.\n")
    print_answer("Does the model beat contacting the richest customers?",
                 model_count, income_count, budget)
    print_answer("Does the model find more responders than the current rule?",
                 model_count, current_count, budget)
    print("\nThis test assumes customer activity was recorded before the campaign. "
          "It measures recorded campaign response. Future purchases, retention, "
          "and the extra sales caused by reaching out are unmeasured.")


if __name__ == "__main__":
    main()
