"""Compare three ways to spend the same outreach budget."""

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS, RESPONSE
from demo_marketing_04_flow import BUDGET_SHARE
from demo_marketing_05_blame import EARLIER
from demo_marketing_06_justify import FIELDS
from demo_marketing_09_spot import SPEND


def compare(label, baseline, model_list):
    baseline_yes = int(baseline[RESPONSE].sum())
    model_yes = int(model_list[RESPONSE].sum())
    difference = model_yes - baseline_yes
    if difference > 0:
        print(f"Yes. The model found {difference} more responders.")
    elif difference < 0:
        print(f"The model found {-difference} fewer responders.")
    else:
        print("Both lists found the same number of responders.")
    for name, contacts in ((label, baseline), ("Model", model_list)):
        print(f"  {name} — {int(contacts[RESPONSE].sum())} of {len(contacts)} said yes "
              f"({contacts[RESPONSE].mean():.1%}).")


def main():
    customers = load_customers()
    channels = list(CHANNELS.values())
    customers["purchases"] = customers[channels].sum(axis=1, min_count=len(channels))
    customers["earlier_offers"] = customers[EARLIER].sum(axis=1, min_count=len(EARLIER))
    eligible = customers.loc[customers[RESPONSE].isin([0, 1])].dropna(
        subset=["INCOME", SPEND, "earlier_offers"]
    )
    train, test = train_test_split(
        eligible, test_size=0.25, random_state=42, stratify=eligible[RESPONSE]
    )
    test = test.sort_index()
    budget = max(1, int(len(test) * BUDGET_SHARE))
    fields = [*FIELDS, SPEND, *EARLIER]
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression())
    model.fit(train[fields], train[RESPONSE])
    ranked = test.assign(chance=model.predict_proba(test[fields])[:, 1])
    model_list = ranked.nlargest(budget, "chance")
    richest = test.nlargest(budget, "INCOME")
    priority = test[[SPEND, "earlier_offers"]].rank(pct=True).mean(axis=1)
    current = test.loc[priority.nlargest(budget).index]

    print(f"We gave each rule {budget} contacts from the same {len(test)} test customers "
          f"(about {BUDGET_SHARE:.0%}). The model learned from a separate group.")
    print("We used customers with known income, spending, earlier offers accepted, "
          "and last-campaign response. We assume the shopping history and five "
          "earlier offers were available before the last campaign.")

    print("\n1. Is the model better at finding responders than contacting the richest customers?")
    compare("Highest reported income", richest, model_list)
    for name, contacts in (("Highest reported income", richest), ("Model", model_list)):
        print(f"  {name} averaged {contacts['purchases'].mean():.1f} recorded purchases "
              f"and {contacts['CUSTOMER_DAYS+'].mean() / 365.25:.2f} years as a customer.")

    print("\n2. Does the model find more responders than our current rule?")
    print("We gave spending and earlier offers accepted equal weight by averaging "
          "their percentile ranks.")
    compare("Current rule", current, model_list)
    print("\nThis replay measures response to a past campaign. Recorded purchases and "
          "time as a customer describe past behavior. Measuring extra sales or "
          "longer retention from outreach would require a future test.")


if __name__ == "__main__":
    main()
