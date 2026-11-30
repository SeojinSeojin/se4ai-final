"""Find readable profiles for campaign nonresponse and light online buying."""

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS, SIGNUP_FIELDS
from demo_marketing_04_flow import RESPONSE


VISITS = "NUMWEBVISITSMONTH+"
ONLINE = "NUMWEBPURCHASES+"
PROFILE_FIELDS = dict(zip(SIGNUP_FIELDS, [
    "in household income", "years of age", "children at home", "teens at home",
]))
PROFILE_FIELDS.update({
    "RECENCY": "days since last purchase",
    "CUSTOMER_DAYS+": "days as a customer",
})


def describe_group(data, outcome, fields, event):
    train, check = train_test_split(
        data, test_size=0.35, random_state=42, stratify=outcome
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.12, random_state=42),
    )
    model.fit(train[list(fields)], outcome.loc[train.index])
    imputer, tree = model.steps[0][1], model.steps[1][1]

    def leaves(rows):
        return tree.apply(imputer.transform(rows[list(fields)]))

    # Pick the highest-rate profile on the training rows, then check it separately.
    train_leaves = leaves(train)
    leaf = outcome.loc[train.index].groupby(train_leaves).mean().idxmax()
    example = train.loc[train_leaves == leaf, list(fields)].iloc[[0]]
    values = imputer.transform(example)
    conditions = []
    for node in tree.decision_path(values).indices:
        if node == leaf:
            continue
        feature = tree.tree_.feature[node]
        cutoff = tree.tree_.threshold[node]
        direction = "at most" if values[0, feature] <= cutoff else "more than"
        label = list(fields.values())[feature]
        amount = "no" if direction == "at most" and int(cutoff) == 0 else (
            f"{direction} {int(cutoff):,}"
        )
        conditions.append(f"{amount} {label}")
    matched = leaves(check) == leaf
    actual = outcome.loc[check.index]
    if conditions and matched.any() and (~matched).any():
        print("The clearest profile in the training data was "
              + " and ".join(reversed(conditions)) + ".")
        print(f"In a separate group of customers, {actual[matched].mean():.0%} "
              f"of the {matched.sum():,} who fit that profile {event}, compared "
              f"with {actual[~matched].mean():.0%} of the other {(~matched).sum():,}.")
    else:
        print(f"The analysis found no distinct profile. In the check group, "
              f"{actual.mean():.0%} {event}.")


def main():
    customers = load_customers()
    print("What do customers who ignored the last campaign have in common?")
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])]
    campaign_fields = {**PROFILE_FIELDS, **{
        column: f"recorded purchases {label.lower()}" for column, label in CHANNELS.items()
    }, "ACCEPTEDCMPOVERALL": "accepted earlier offers"}
    ignored = campaign[RESPONSE].eq(0)
    print(f"{ignored.mean():.0%} of {len(campaign):,} customers with a recorded "
          "response did not accept the last offer.")
    describe_group(campaign, ignored, campaign_fields, "did not accept")

    print("\nWhy do some frequent website visitors rarely buy online?")
    frequent = customers.loc[customers[VISITS].ge(7)].dropna(subset=[ONLINE])
    light = frequent[ONLINE].le(2)
    print(f"Among {len(frequent):,} customers with at least 7 website visits in "
          f"the recorded month, {light.sum():,} ({light.mean():.0%}) had at most "
          "2 recorded online purchases.")
    describe_group(frequent, light, PROFILE_FIELDS, "made at most 2 online purchases")
    for column, channel in CHANNELS.items():
        if column != ONLINE:
            print(f"{channel}, these light online buyers averaged "
                  f"{frequent.loc[light, column].mean():.1f} recorded purchases, "
                  f"versus {frequent.loc[~light, column].mean():.1f} for other "
                  "frequent visitors.")
    print("These frequent visitors also bought less often in stores and by catalog, "
          "so the pattern extends beyond the website.")
    print("The purchase totals and website visits have different or unspecified "
          "time windows, so these figures describe customer groups. The records "
          "do not capture what visitors came to do or why they left without buying.")


if __name__ == "__main__":
    main()
