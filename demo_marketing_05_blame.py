"""Find interpretable customer profiles for campaign response and browsing."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
VISITS = "NUMWEBVISITSMONTH"
CHANNELS = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]
PRIOR_CAMPAIGNS = [f"ACCEPTEDCMP{number}" for number in range(1, 6)]
FEATURES = {
    "INCOME": "annual household income",
    "KIDHOME": "number of children at home",
    "TEENHOME": "number of teenagers at home",
    "RECENCY": "days since the last purchase",
    "AGE": "customer age in years",
    "CUSTOMER_DAYS": "days as a customer",
}


def read_moot(path):
    data = pd.read_csv(path, na_values="?")
    data = data.drop(columns=[name for name in data if name.endswith("X")])
    data = data.rename(columns=lambda name: name.rstrip("+-"))
    for name in data:
        if name[0].isupper():
            data[name] = pd.to_numeric(data[name])
    return data


def describe_rule(model, names, path):
    bounds = {}
    for node, child in zip(path, path[1:]):
        name = names[model.tree_.feature[node]]
        threshold = model.tree_.threshold[node]
        relation = "at most" if child == model.tree_.children_left[node] else "more than"
        # All predictors in this dataset are recorded as whole numbers.
        bounds[name, relation] = int(threshold)
    return " and ".join(
        f"{name} was {relation} {threshold:,}"
        for (name, relation), threshold in bounds.items()
    )


def show_profile(features, outcome, labels, event):
    x_train, x_test, y_train, y_test = train_test_split(
        features, outcome, test_size=0.35, random_state=42, stratify=outcome
    )
    imputer = SimpleImputer(strategy="median")
    train = imputer.fit_transform(x_train)
    test = imputer.transform(x_test)
    model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.10, random_state=42)
    model.fit(train, y_train)

    # Select the profile on training data, then measure it on held-out customers.
    leaf = model.apply(train)
    highest_risk_leaf = y_train.groupby(leaf).mean().idxmax()
    sample = (leaf == highest_risk_leaf).argmax()
    path = model.decision_path(train[sample:sample + 1]).indices
    names = [labels[name] for name in imputer.get_feature_names_out()]
    rule = describe_rule(model, names, path)
    auc = roc_auc_score(y_test, model.predict_proba(test)[:, 1])
    if not rule:
        print(f"The tree found no distinct profile for customers who {event}.")
        return

    in_profile = model.apply(test) == highest_risk_leaf
    group = y_test[in_profile]
    others = y_test[~in_profile]
    print(f"The strongest pattern in the training data was customers whose {rule}.")
    print(
        f"In the held-out sample, {group.sum()} of {len(group)} matching customers "
        f"({group.mean():.0%}) {event}. Among other customers, "
        f"{others.sum()} of {len(others)} ({others.mean():.0%}) {event}."
    )
    print(f"On a scale where 50% is chance, the model's ranking score was {auc:.0%}.")


def main():
    data = read_moot(DATA)

    campaign = data.loc[data["RESPONSE"].isin([0, 1])].copy()
    campaign["prior_acceptances"] = campaign[PRIOR_CAMPAIGNS].sum(
        axis=1, min_count=len(PRIOR_CAMPAIGNS)
    )
    campaign_labels = {**FEATURES, "prior_acceptances": "number of earlier offers accepted"}
    ignored = campaign["RESPONSE"].eq(0)

    print("1. What do customers who ignored the last campaign have in common?")
    print(f"{ignored.sum():,} of {len(ignored):,} customers ({ignored.mean():.0%}) did not accept.")
    show_profile(campaign[list(campaign_labels)], ignored, campaign_labels, "did not accept")
    print("Use this profile as one input when deciding whom to contact on a limited budget.")

    print("\n2. Why do some customers visit the website often but rarely buy?")
    shopping = data.dropna(subset=[VISITS, *CHANNELS]).copy()
    purchases = shopping[CHANNELS].sum(axis=1)
    frequent = shopping[VISITS].ge(7)
    few_purchases = purchases.le(5)
    print(
        "Here, frequent means at least 7 website visits in a month. "
        "Few purchases means 5 or fewer recorded orders across the website, "
        "catalog and stores combined."
    )
    print(
        f"{(frequent & few_purchases).sum():,} of {frequent.sum():,} frequent visitors "
        f"({few_purchases[frequent].mean():.0%}) made few purchases, compared with "
        f"{few_purchases[~frequent].mean():.0%} of other visitors."
    )
    show_profile(
        shopping.loc[frequent, list(FEATURES)],
        few_purchases[frequent],
        FEATURES,
        "made few purchases",
    )
    print(
        "The data describes who tends to browse often and buy little. "
        "It does not record their motives or what happened during individual visits."
    )


if __name__ == "__main__":
    main()
