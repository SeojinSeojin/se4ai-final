"""Find customer traits associated with campaign silence and light online buying."""

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_03_certify import compare


PROFILE = {
    "INCOME": "recorded income",
    "KIDHOME": "the number of young children at home",
    "TEENHOME": "the number of teenagers at home",
    "RECENCY": "time since the last purchase in days",
    "CUSTOMER_DAYS": "time as a customer in days",
}


def show_pattern(customers, outcome, fields, label):
    """Learn a single readable split and report its rates on held-out customers."""
    train, check = train_test_split(
        customers, test_size=0.3, random_state=42, stratify=customers[outcome]
    )
    columns = list(fields)
    imputer = SimpleImputer(strategy="median")
    tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=40, random_state=42)
    tree.fit(imputer.fit_transform(train[columns]), train[outcome])
    feature = tree.tree_.feature[0]
    if feature < 0:
        print("  The customer records yielded no clear dividing line.")
        return

    field = columns[feature]
    cutoff = tree.tree_.threshold[0]
    known = check.dropna(subset=[field])
    lower = known[field].le(cutoff)
    print(f"  In a separate check group, the share who {label} was:")
    for group, direction in [(lower, "or less"), (~lower, "or more")]:
        boundary = int(cutoff) + int(direction == "or more")
        condition = "zero" if boundary == 0 and direction == "or less" else (
            f"{boundary:,} {direction}"
        )
        print(
            f"    {known.loc[group, outcome].mean():.0%} when {fields[field]} was "
            f"{condition} ({group.sum():,} customers)."
        )


def main():
    customers = load_customers()
    campaign = customers.dropna(subset=["RESPONSE"]).assign(
        ignored=lambda rows: rows["RESPONSE"].eq(0)
    )
    print("What do customers who ignored the last campaign have in common?")
    print(f"  {campaign['ignored'].sum():,} of {len(campaign):,} customers did not respond.")
    show_pattern(
        campaign, "ignored",
        {**PROFILE, "ACCEPTEDCMPOVERALL": "the number of earlier offers accepted"},
        "ignored the last campaign",
    )

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    visits = customers.dropna(subset=["NUMWEBVISITSMONTH", CHANNELS[0]])
    frequent = visits.loc[visits["NUMWEBVISITSMONTH"].ge(7)].assign(
        light=lambda rows: rows[CHANNELS[0]].le(2)
    )
    print(
        f"  Among {len(frequent):,} customers with at least 7 website visits in a month, "
        f"{frequent['light'].sum():,} recorded 2 or fewer online purchases."
    )
    show_pattern(frequent, "light", PROFILE, "made 2 or fewer online purchases")

    offline = frequent[CHANNELS[1:]].sum(axis=1, min_count=len(CHANNELS) - 1)
    light, others, interval, _, _ = compare(offline, frequent["light"])
    print(
        f"  Light online buyers averaged {light:.1f} store and catalog purchases combined, "
        f"versus {others:.1f} for other frequent visitors."
    )
    if interval.high < 0:
        print("  They also bought less through those channels, suggesting lighter shopping overall.")
    print("  The records show shopping patterns. The reasons for individual visits are unknown.")


if __name__ == "__main__":
    main()
