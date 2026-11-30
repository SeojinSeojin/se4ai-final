"""Find customer profiles associated with nonresponse and low online purchasing."""

from math import floor
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FEATURES = {
    "INCOME": "reported income",
    "KIDHOME": "number of children at home",
    "TEENHOME": "number of teenagers at home",
    "RECENCY": "days since the last purchase",
    "CUSTOMER_DAYS": "days as a customer",
}
VISITS = "NUMWEBVISITSMONTH"
WEB = "NUMWEBPURCHASES"


def load_customers():
    raw = pd.read_csv(DATA, na_values="?")
    columns = {}
    for header in raw:
        if header.endswith("X"):
            continue
        name = header.removesuffix("+").removesuffix("-")
        values = raw[header]
        columns[name] = pd.to_numeric(values) if name[0].isupper() else values
    return pd.DataFrame(columns)


def describe_profile(customers, outcome, outcome_words, features):
    # Learn the profile on one sample and measure its rate on untouched records.
    predictors = customers[list(features)]
    known = predictors.notna().all(axis=1)
    if not known.all():
        print(f"Profile check omits {(~known).sum():,} records with missing customer details.")
    x_train, x_check, y_train, y_check = train_test_split(
        predictors.loc[known], outcome.loc[known],
        test_size=0.30, stratify=outcome.loc[known], random_state=42,
    )
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.10, random_state=42)
    tree.fit(x_train, y_train)
    train_rates = y_train.groupby(tree.apply(x_train)).mean()
    leaf = train_rates.idxmax()
    if len(train_rates) < 2:
        print("The model found no customer profile to check.")
        return

    sample = x_train.loc[tree.apply(x_train) == leaf].iloc[[0]]
    path = tree.decision_path(sample).indices
    conditions = []
    for node, child in zip(path, path[1:]):
        field = x_train.columns[tree.tree_.feature[node]]
        cutoff = floor(tree.tree_.threshold[node])
        if child == tree.tree_.children_left[node]:
            if field == "ACCEPTEDCMPOVERALL" and cutoff == 0:
                conditions.append("no earlier campaign acceptances")
                continue
            conditions.append(f"{features[field]} of {cutoff:,} or less")
        else:
            conditions.append(f"{features[field]} of {cutoff + 1:,} or more")

    in_profile = tree.apply(x_check) == leaf
    profile = y_check[in_profile]
    others = y_check[~in_profile]
    if profile.empty or others.empty:
        print("The records set aside for checking could not support this comparison.")
        return
    print(f"The model flagged customers with {' and '.join(conditions)}.")
    print(
        f"In records set aside to check that pattern, {profile.sum():,} of "
        f"{len(profile):,} ({profile.mean():.0%}) {outcome_words}, compared with "
        f"{others.sum():,} of {len(others):,} ({others.mean():.0%}) among everyone "
        "else in the same check."
    )
    if profile.mean() <= others.mean():
        print("The higher rate did not carry over to the records set aside for checking.")


def main():
    customers = load_customers()
    print("1. What do customers who ignored the last campaign have in common?")
    campaign = customers.loc[customers["RESPONSE"].isin([0, 1])]
    ignored = campaign["RESPONSE"].eq(0)
    print(f"{ignored.sum():,} of {len(campaign):,} customers ({ignored.mean():.0%}) did not respond.")
    campaign_features = {
        **FEATURES,
        "ACCEPTEDCMPOVERALL": "number of earlier campaigns accepted",
    }
    describe_profile(campaign, ignored, "did not respond", campaign_features)

    print("\n2. Why do some frequent website visitors hardly ever buy?")
    frequent = customers.loc[customers[VISITS].ge(7)].dropna(subset=[WEB])
    low_online = frequent[WEB].le(2)
    print(
        f"Among {len(frequent):,} customers with at least seven website visits in a month "
        f"and a recorded online purchase count, {low_online.sum():,} "
        f"({low_online.mean():.0%}) had two or fewer online purchases on record."
    )
    describe_profile(frequent, low_online, "had two or fewer online purchases", FEATURES)

    for channel in ("store", "catalog"):
        counts = frequent[f"NUM{channel.upper()}PURCHASES"]
        low_median = counts[low_online].median()
        other_median = counts[~low_online].median()
        print(
            f"Median {channel} purchases were {low_median:g} for frequent visitors with "
            f"few online purchases and {other_median:g} for the other frequent visitors."
        )
    print(
        "The lower store and catalog counts point to lighter shopping overall in this "
        "group. The purchase and visit counts do not establish a per-visit conversion "
        "rate, and the records show patterns without revealing customers' reasons."
    )


if __name__ == "__main__":
    main()
