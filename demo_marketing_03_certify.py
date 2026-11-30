"""Check whether two customer groups differ in the retailer's records."""

from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, load_customers


def show_teen_shopping(customers):
    measures = CHANNELS + ["MNTTOTAL"]
    known = customers.dropna(subset=["TEENHOME", *measures])
    has_teen = known["TEENHOME"].gt(0)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    accuracy, _, p_value = permutation_test_score(
        model, known[measures], has_teen, scoring="balanced_accuracy",
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        n_permutations=199, random_state=42,
    )
    averages = known.groupby(has_teen)[measures].mean()
    print("1. Do households with teenagers shop differently?")
    if p_value < 0.05:
        print("   Yes. Their shopping patterns differ in these records.")
    else:
        print("   The records give no clear evidence of a difference.")
    print(f"   Average per customer ({has_teen.sum():,} with teens, "
          f"{(~has_teen).sum():,} without), with teens first:")
    labels = ["Online purchases", "Catalog purchases", "In-store purchases", "Total spending"]
    for measure, label in zip(measures, labels):
        print(f"   {label}: {averages.loc[True, measure]:,.1f} vs "
              f"{averages.loc[False, measure]:,.1f}")
    print(f"   Shopping habits identified the two groups with {accuracy:.1%} accuracy "
          f"on held-out customers, giving both groups equal weight (50% chance baseline, "
          f"p = {p_value:.3f}).")


def show_wine_response(customers):
    cutoff = customers["MNTWINES"].quantile(0.75)
    known = customers.dropna(subset=["MNTWINES"])
    earlier = [
        name for name in known if name.startswith("ACCEPTEDCMP") and name[-1].isdigit()
    ]
    earlier_responses = known[earlier]
    accepted_earlier = earlier_responses.eq(1).any(axis=1)
    accepted_earlier = accepted_earlier.where(
        accepted_earlier | earlier_responses.notna().all(axis=1)
    )
    print("\n2. Do big wine buyers respond more often?")
    print(f"   Big wine buyers are roughly the top quarter by recorded wine spending "
          f"({cutoff:,.0f} or more, including ties).")
    for label, response in [
        ("Latest campaign", known["RESPONSE+"]),
        ("At least one of five earlier campaigns", accepted_earlier),
    ]:
        buyers = known["MNTWINES"].ge(cutoff)
        high = response[buyers].dropna()
        rest = response[~buyers].dropna()
        high_yes, rest_yes = int(high.sum()), int(rest.sum())
        _, p_value = fisher_exact([
            [high_yes, len(high) - high_yes], [rest_yes, len(rest) - rest_yes],
        ])
        # Allow for two comparisons at an overall 5% significance level.
        if p_value < 0.025:
            answer = "Yes, they responded more often." if high.mean() > rest.mean() else (
                "They responded less often."
            )
        else:
            answer = "The records give no clear evidence of a difference."
        print(f"   {label}: {answer} {high.mean():.1%} ({high_yes:,}/{len(high):,}) "
              f"vs {rest.mean():.1%} ({rest_yes:,}/{len(rest):,}), "
              f"big wine buyers first (p = {p_value:.2g}).")
    print("   These are past response rates. A randomized outreach test would measure "
          "whether contacting big wine buyers produces extra sales.")


def main():
    customers = load_customers()
    show_teen_shopping(customers)
    show_wine_response(customers)


if __name__ == "__main__":
    main()
