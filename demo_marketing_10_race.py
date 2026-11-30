"""Compare three outreach lists on the same held-out campaign records."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, TENURE
from demo_marketing_04_flow import COUPON_SHARE
from demo_marketing_06_justify import FEATURES, PURCHASES
from demo_marketing_09_spot import INCOME, TOTAL

PAST_ACCEPTS = "ACCEPTEDCMPOVERALL"


def report(advice, baseline, question, baseline_name):
    print(f"\n{question}")
    advice_yes = int(advice[RESPONSE].sum())
    baseline_yes = int(baseline[RESPONSE].sum())
    difference = advice_yes - baseline_yes
    if difference:
        answer = "Yes" if difference > 0 else "No"
        direction = "more" if difference > 0 else "fewer"
        print(f"  {answer}. Our list found {abs(difference)} {direction} responders "
              "in this campaign.")
    else:
        print("  Both lists found the same number of responders in this campaign.")
    for name, ranked in [("Our list", advice), (baseline_name, baseline)]:
        count = int(ranked[RESPONSE].sum())
        print(f"  {name} had {count} responders out of {len(ranked)} "
              f"({ranked[RESPONSE].mean():.1%}), with an average of "
              f"{ranked[PURCHASES].mean():.1f} recorded purchases and "
              f"{ranked[TENURE].mean():,.0f} days as a customer.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers[RESPONSE].isin([0, 1])].copy()
    customers[PURCHASES] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    history, candidates = train_test_split(
        customers, test_size=0.30, random_state=42, stratify=customers[RESPONSE]
    )
    candidates = candidates.sort_index().copy()
    slots = int(len(candidates) * COUPON_SHARE)

    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(history[FEATURES], history[RESPONSE])
    measures = candidates[[PURCHASES, TENURE]].copy()
    measures["response chance"] = model.predict_proba(candidates[FEATURES])[:, 1]
    advice_score = measures.rank(pct=True).fillna(0).mean(axis=1)
    current_score = candidates[[TOTAL, PAST_ACCEPTS]].rank(pct=True).fillna(0).mean(axis=1)

    print(f"Each rule gets {slots} contacts among the same {len(candidates):,} customers "
          f"(about {COUPON_SHARE:.0%}). Their campaign responses were only used to evaluate the lists.")
    print("Our rule gives equal weight to ranks for recorded purchases, time as a "
          "customer and estimated response chance.")
    print("We give spending and earlier offers accepted equal weight in the current rule.")

    advice = candidates.loc[advice_score.nlargest(slots).index]
    report(advice, candidates.nlargest(slots, INCOME),
           "Would our advice beat contacting the richest customers?", "Highest-income list")
    report(advice, candidates.loc[current_score.nlargest(slots).index],
           "Would our advice find more responders than the current rule?", "Current list")
    print("\nPurchase counts and time as a customer describe past behavior. "
          "Future purchases, retention and the extra sales caused by outreach are unknown.")


if __name__ == "__main__":
    main()
