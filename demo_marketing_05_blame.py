"""Describe last-campaign nonresponse and frequent browsing with few orders."""

from math import floor

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS, RESPONSE


WEB = CHANNELS["Online"]
VISITS = "NUMWEBVISITSMONTH+"
EARLIER = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]


def describe_pattern(customers, outcome, fields, result):
    """Find an easy-to-read group in training data and check it on held-out rows."""
    train, test = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=outcome
    )
    columns = list(fields)
    train_y, test_y = outcome.loc[train.index], outcome.loc[test.index]
    model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.10, random_state=42)
    model.fit(train[columns], train_y)
    train_leaves = model.apply(train[columns])
    leaf = train_y.groupby(train_leaves).mean().idxmax()
    structure = model.tree_
    conditions = {}
    node = leaf
    while node != 0:
        parents = (structure.children_left == node) | (structure.children_right == node)
        parent = parents.nonzero()[0][0]
        operator = "at most" if structure.children_left[parent] == node else "more than"
        column = columns[structure.feature[parent]]
        threshold = structure.threshold[parent]
        if column not in {"INCOME", "MNTWINES"}:
            threshold = floor(threshold)
        # Walking from the leaf encounters the tighter bound first.
        conditions.setdefault((column, operator), f"{threshold:,.2f}".rstrip("0").rstrip("."))
        node = parent

    matched = model.apply(test[columns]) == leaf
    scores = model.predict_proba(test[columns])[:, 1]
    if conditions and matched.any():
        rules = [f"{operator} {value} {fields[column]}"
                 for (column, operator), value in reversed(conditions.items())]
        print("The group the model flagged had " + " and ".join(rules) + ".")
        print(f"In a separate check, {test_y[matched].mean():.0%} of that group "
              f"({matched.sum():,} customers) {result}, compared with "
              f"{test_y.mean():.0%} overall ({len(test):,} customers).")
    auc = roc_auc_score(test_y, scores)
    print(f"On that check, the model ranked the two kinds of customers correctly "
          f"{auc:.0%} of the time on average, counting ties as half (chance is 50%).")


def main():
    customers = load_customers()
    customers["earlier_offers"] = customers[EARLIER].sum(axis=1, min_count=len(EARLIER))
    campaign_fields = {
        "earlier_offers": "accepted offers from the previous five campaigns",
        "RECENCY": "days since the last purchase",
        "MNTWINES": "in recorded wine spend",
        "CUSTOMER_DAYS+": "days as a customer",
    }

    print("1. What did customers who ignored the last campaign have in common?")
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])].dropna(
        subset=list(campaign_fields)
    )
    ignored = campaign[RESPONSE].eq(0)
    print(f"{ignored.sum():,} of {len(campaign):,} customers with complete records "
          f"didn't respond ({ignored.mean():.0%}).")
    for mask, label in [(ignored, "Nonresponders"), (~ignored, "Responders")]:
        group = campaign.loc[mask]
        print(f"{label} averaged {group['RECENCY'].mean():.0f} days since their last "
              f"purchase. {group['earlier_offers'].eq(0).mean():.0%} had accepted "
              f"none of the previous five offers.")
    describe_pattern(campaign, ignored, campaign_fields, "didn't respond")

    print("\n2. Why do some customers visit the website often but rarely buy online?")
    web_fields = {
        "INCOME": "in reported household income",
        "KIDHOME": "young children at home",
        "TEENHOME": "teenagers at home",
        "RECENCY": "days since the last purchase",
    }
    visits = customers[VISITS].quantile(0.75)
    frequent = customers.loc[customers[VISITS].ge(visits)].dropna(
        subset=[*CHANNELS.values(), *web_fields]
    )
    few = frequent[WEB].le(2)
    print(f"Among {len(frequent):,} customers with complete records and at least "
          f"{visits:g} visits in a month (the upper-quarter cutoff, including ties), "
          f"{few.sum():,} ({few.mean():.0%}) had two or fewer recorded online purchases.")
    describe_pattern(frequent, few, web_fields, "had two or fewer online purchases")
    for channel in ("In store", "By catalog"):
        count = frequent[CHANNELS[channel]]
        print(f"{channel}, these customers averaged {count[few].mean():.1f} purchases "
              f"versus {count[~few].mean():.1f} for other frequent visitors.")
    print("Visits cover one month. Purchase counts use the purchase history in the file, "
          "so these figures cannot measure the share of visits that became purchases. "
          "The patterns describe who buys less. The records do not show what stopped them.")


if __name__ == "__main__":
    main()
