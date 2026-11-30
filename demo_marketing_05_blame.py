"""Explain last-campaign nonresponse and light online buying."""
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MIN_VISITS = 6
MAX_WEB_PURCHASES = 2
PRIOR_CAMPAIGNS = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]

SHOPPING_SIGNALS = {
    "RECENCY": "days since the last purchase",
    "INCOME": "household income",
    "KIDHOME": "children at home",
    "TEENHOME": "teenagers at home",
    "CUSTOMER_DAYS": "time as a customer",
    "NUMDEALSPURCHASES": "purchases made with a deal",
    "NUMSTOREPURCHASES": "store purchases",
    "NUMCATALOGPURCHASES": "catalog purchases",
    "MNTTOTAL": "total recorded spending",
}


def load_customers():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers = customers.rename(columns=lambda name: name.rstrip("+-"))
    for column in customers.columns:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column])
    customers["prior_offers"] = customers[PRIOR_CAMPAIGNS].sum(
        axis=1, min_count=len(PRIOR_CAMPAIGNS)
    )
    return customers


def explain_model(customers, outcome, signals):
    features = customers[list(signals)]
    train_x, test_x, train_y, test_y = train_test_split(
        features, outcome, test_size=0.3, stratify=outcome, random_state=42
    )
    model = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression())
    model.fit(train_x, train_y)
    auc = roc_auc_score(test_y, model.predict_proba(test_x)[:, 1])
    importance = permutation_importance(
        model, test_x, test_y, scoring="roc_auc", n_repeats=15, random_state=42
    )
    ranked = sorted(zip(importance.importances_mean, signals), reverse=True)
    top = [signals[column] for score, column in ranked[:3] if score > 0]
    print(
        f"  In the held-out sample, the model ranked a customer in the target group "
        f"above a comparison customer {auc:.0%} of the time (counting ties as half)."
    )
    if top:
        print(f"  The most useful model clues were {', '.join(top)}.")


def explain_campaign(customers):
    labeled = customers[customers["RESPONSE"].isin([0, 1])]
    ignored = labeled["RESPONSE"].eq(0)
    nonresponders = labeled[ignored]
    responders = labeled[~ignored]
    print("1. What do customers who ignored the last campaign have in common?")
    print(f"  {ignored.sum():,} of {len(labeled):,} customers ({ignored.mean():.0%}) did not respond.")
    for group, label in [(nonresponders, "Nonresponders"), (responders, "Responders")]:
        prior = group["prior_offers"].dropna()
        print(
            f"  {label} last bought {group['RECENCY'].mean():.0f} days ago on average. "
            f"{prior.gt(0).mean():.0%} had accepted at least one earlier offer."
        )
    signals = {
        **SHOPPING_SIGNALS,
        "prior_offers": "earlier offers accepted",
        "NUMWEBPURCHASES": "online purchases",
        "NUMWEBVISITSMONTH": "website visits",
    }
    explain_model(labeled, ignored, signals)
    print("  For the next mail or phone test, start with recent buyers who accepted an earlier offer.")


def explain_browsing(customers):
    frequent = customers[
        customers["NUMWEBVISITSMONTH"].ge(MIN_VISITS) & customers["NUMWEBPURCHASES"].notna()
    ]
    light = frequent["NUMWEBPURCHASES"].le(MAX_WEB_PURCHASES)
    print("\n2. Why do some people visit the website a lot but hardly ever buy?")
    print(
        f"  Among {len(frequent):,} customers with {MIN_VISITS}+ website visits in a month, "
        f"{light.sum():,} ({light.mean():.0%}) had {MAX_WEB_PURCHASES} or fewer recorded online purchases."
    )
    for group, label in [(frequent[light], "Light online buyers"), (frequent[~light], "Other frequent visitors")]:
        print(
            f"  {label} averaged {group['NUMWEBVISITSMONTH'].mean():.1f} monthly visits, "
            f"{group['NUMSTOREPURCHASES'].mean():.1f} store purchases and "
            f"{group['NUMCATALOGPURCHASES'].mean():.1f} catalog purchases. "
            f"Their median number of deal purchases was {group['NUMDEALSPURCHASES'].median():g}, "
            f"and their median household income was {group['INCOME'].median():,.0f}."
        )
    explain_model(frequent, light, SHOPPING_SIGNALS)
    print(
        "  The group bought less in stores and through the catalog too. "
        "That points to lighter shopping overall. Checkout friction and browsing "
        "for information are possibilities this data cannot distinguish."
    )
    print("  The visit and purchase counts do not establish a per-visit conversion rate.")


def main():
    customers = load_customers()
    explain_campaign(customers)
    explain_browsing(customers)


if __name__ == "__main__":
    main()
