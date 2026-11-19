"""Compare three ways to spend the same outreach budget."""

from demo_marketing_01_remember import load_customers
from demo_marketing_07_choose import CONTACT_BUDGET, rank_customers
from demo_marketing_08_fix import CHANNELS

HISTORY = ["MNTTOTAL", "ACCEPTEDCMPOVERALL"]


def compare(question, model_list, baseline_list, baseline_name):
    print(f"\n{question}")
    for name, selected in [("Response model", model_list), (baseline_name, baseline_list)]:
        yes = int(selected["RESPONSE"].sum())
        print(f"  {name} — {yes} of {len(selected)} responded ({yes / len(selected):.0%})."
              f" Average past purchases {selected['PURCHASES'].mean():.1f},"
              f" average days as a customer {selected['CUSTOMER_DAYS'].mean():,.0f}.")
    gap = int(model_list["RESPONSE"].sum() - baseline_list["RESPONSE"].sum())
    if gap:
        direction = "more" if gap > 0 else "fewer"
        answer = "Yes" if gap > 0 else "No"
        print(f"  {answer}. The response model found {abs(gap)} {direction} " +
              ("responder." if abs(gap) == 1 else "responders."))
    else:
        print("  The two lists found the same number of responders.")


def main():
    customers = load_customers()
    customers = customers.loc[customers["RESPONSE"].isin([0, 1])].copy()
    customers["PURCHASES"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    ranked, lookups = rank_customers(customers)
    candidates = customers.loc[ranked.index].sort_index()
    model_list = customers.loc[ranked.head(CONTACT_BUDGET).index]
    richest = candidates.sort_values("INCOME", ascending=False, kind="stable")
    history_score = candidates[HISTORY].rank(pct=True).mean(axis=1, skipna=False)
    current = candidates.loc[history_score.sort_values(ascending=False, kind="stable").index]

    print("WHICH CONTACT LIST MAKES THE MOST OF SAM'S BUDGET?")
    print(f"Each list gets {len(model_list)} contacts from the same {len(candidates):,} "
          f"customers. The model learned from {lookups} other customers' responses. "
          "We checked the recorded responses after picking the lists.")
    print("The income list puts unknown incomes last. The current rule gives equal "
          "weight to customers' spending rank and earlier campaign acceptance rank. "
          "Both rules break ties by CSV order.")

    compare("Is the response model better than calling the richest customers?",
            model_list, richest.head(CONTACT_BUDGET), "Highest recorded income")
    compare("Does it find more responders than our spending and past-campaign rule?",
            model_list, current.head(CONTACT_BUDGET), "Highest spending and past acceptance")

    print("\nThis replay measures response to one past campaign. Purchase counts and days "
          "as a customer describe past behavior. Future purchases, retention and the effect "
          "of a call or mailing remain unknown.")


if __name__ == "__main__":
    main()
