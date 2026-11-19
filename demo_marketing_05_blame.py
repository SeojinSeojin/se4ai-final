"""Explain patterns in campaign nonresponse and frequent browsing."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import RESPONSE


VISITS = "NUMWEBVISITSMONTH+"
PROFILE = {
    "RECENCY": "days since last purchase",
    "CUSTOMER_DAYS+": "days as a customer",
    "INCOME": "reported income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "AGE": "age in years",
}
CAMPAIGN_PROFILE = {
    **PROFILE,
    "MNTWINES": "recorded wine spend",
    **dict(zip(CHANNELS, ["online purchases", "catalog purchases", "store purchases"])),
    VISITS: "monthly website visits",
    "earlier acceptances": "earlier campaigns accepted",
}


def show_pattern(customers, outcome, labels, description):
    """Find a simple profile on one sample and count outcomes on another."""
    features = list(labels)
    train, test = train_test_split(
        customers, test_size=0.30, random_state=42, stratify=customers[outcome]
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(max_depth=1, min_samples_leaf=0.10, random_state=42),
    )
    model.fit(train[features], train[outcome])
    imputer, classifier = model.named_steps.values()
    tree = classifier.tree_
    train_leaves = classifier.apply(imputer.transform(train[features]))
    rates = train.groupby(train_leaves)[outcome].mean()
    leaf = rates.idxmax()
    test_leaves = classifier.apply(imputer.transform(test[features]))

    if tree.node_count == 1:
        print("The customer details did not yield a distinct group.")
        return
    feature = features[tree.feature[0]]
    threshold = tree.threshold[0]
    lower = leaf == tree.children_left[0]
    if feature == "earlier acceptances" and 0 <= threshold < 1:
        rule = "No earlier campaigns accepted" if lower else "Accepted an earlier campaign"
    else:
        direction = "at most" if lower else "more than"
        amount = f"{threshold:,.2f}".rstrip("0").rstrip(".")
        rule = f"{labels[feature].capitalize()} of {direction} {amount}"
    group = test.loc[test_leaves == leaf, outcome]
    others = test.loc[test_leaves != leaf, outcome]
    if group.empty or others.empty or group.mean() <= others.mean():
        print("The pattern found in one sample did not hold up in a separate sample.")
        return
    print("One group stood out on customers held back from the analysis:")
    print(f"  {rule}")
    print(f"  {group.sum():,} of {len(group):,} ({group.mean():.0%}) {description}, "
          f"versus {others.sum():,} of {len(others):,} ({others.mean():.0%}) outside that group.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    earlier = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])].copy()
    campaign["ignored"] = campaign[RESPONSE].eq(0)
    campaign["earlier acceptances"] = campaign[earlier].sum(axis=1, min_count=len(earlier))

    print("1. What do customers who ignored the last campaign have in common?")
    print(f"{campaign['ignored'].sum():,} of {len(campaign):,} customers "
          f"({campaign['ignored'].mean():.0%}) had no recorded response.")
    show_pattern(campaign, "ignored", CAMPAIGN_PROFILE, "had no recorded response")

    shopping = customers.dropna(subset=[VISITS, *CHANNELS]).copy()
    shopping["total purchases"] = shopping[CHANNELS].sum(axis=1)
    visit_cutoff = shopping[VISITS].quantile(0.75, interpolation="higher")
    purchase_cutoff = shopping["total purchases"].quantile(0.25, interpolation="lower")
    browsers = shopping.loc[shopping[VISITS].ge(visit_cutoff)].copy()
    browsers["rare buyer"] = browsers["total purchases"].le(purchase_cutoff)

    print("\n2. Why do some people visit the website a lot but hardly ever buy?")
    print(f"Among {len(browsers):,} customers with at least {visit_cutoff:g} monthly website visits, "
          f"{browsers['rare buyer'].sum():,} made at most {purchase_cutoff:g} recorded purchases "
          "across all channels.")
    print("The cutoffs use the upper quarter for visits and lower quarter for purchases "
          "across customers with both measures, including ties.")
    show_pattern(browsers, "rare buyer", PROFILE, "bought that infrequently")
    print("The records show who tends to buy less. To learn why, we'd need evidence "
          "about what customers did on the site or what stopped them from buying.")
    print("Website visits are monthly and the purchase period is unspecified, "
          "so these counts cannot give a website conversion rate.")


if __name__ == "__main__":
    main()
