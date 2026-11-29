"""Check two customer-group claims for Sam."""

from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS, RESPONSE


def main():
    customers = load_customers()
    shopping = {"Total spend": "MNTTOTAL", **CHANNELS,
                "Deal purchases": "NUMDEALSPURCHASES+"}
    known = customers.dropna(subset=["TEENHOME", *shopping.values()])
    has_teen = known["TEENHOME"].gt(0)
    habits = known[list(shopping.values())]
    auc, _, p_value = permutation_test_score(
        make_pipeline(StandardScaler(), LogisticRegression()),
        habits, has_teen, scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        n_permutations=199, random_state=42,
    )

    print("1. Do households with teenagers shop differently?")
    if p_value < 0.05:
        print("Yes, the recorded shopping habits differ between the two groups.")
    else:
        print("The recorded shopping habits give no clear evidence of a difference.")
    print(f"Average per customer with teens ({has_teen.sum():,}) "
          f"versus without teens ({(~has_teen).sum():,}):")
    for label, column in shopping.items():
        print(f"  {label}: {habits.loc[has_teen, column].mean():,.1f} "
              f"vs {habits.loc[~has_teen, column].mean():,.1f}")
    print(f"On held-out customers, the model ranked a household with teens above "
          f"one without teens {auc:.0%} of the time (50% is chance, p = {p_value:.3f}).")
    print("The comparison includes all households with known shopping and teen data "
          "and describes an association.")

    print("\n2. Do our big wine buyers respond more to campaigns?")
    wine = customers["MNTWINES"]
    cutoff = wine.quantile(0.75)
    known = customers.dropna(subset=["MNTWINES", RESPONSE])
    big = known["MNTWINES"].ge(cutoff)
    high = known.loc[big, RESPONSE]
    rest = known.loc[~big, RESPONSE]
    high_yes, rest_yes = int(high.sum()), int(rest.sum())
    _, p_value = fisher_exact(
        [[high_yes, len(high) - high_yes], [rest_yes, len(rest) - rest_yes]],
        alternative="greater",
    )

    if p_value < 0.05:
        print("Yes, big wine buyers responded more often to the last recorded campaign.")
    else:
        print("The last recorded campaign gives no clear evidence of a higher response rate.")
    print(f"Big buyers spent at least {cutoff:g} on wine, the top-quarter cutoff "
          "including ties.")
    print(f"  Big wine buyers: {high_yes:,} of {len(high):,} responded ({high.mean():.1%}).")
    print(f"  Everyone else: {rest_yes:,} of {len(rest):,} responded ({rest.mean():.1%}).")
    print(f"  Difference: {100 * (high.mean() - rest.mean()):+.1f} percentage points "
          f"(p = {p_value:.3g}).")
    print("These are past response rates. A future outreach test can measure "
          "how many extra responses the campaign generates.")


if __name__ == "__main__":
    main()
