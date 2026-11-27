"""Estimate churn differences for two proposed telco retention offers."""

from collections import defaultdict
from statistics import mean

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES, tenure_group
from demo_telco_05_blame import probability
from demo_telco_07_blame import CONTEXT, fit


def churn_comparison(rows, field, new_value):
    categories = [name for name in (*SERVICES, *CONTEXT) if name != field]
    changed = [row[field] == new_value for row in rows]
    bills = [(row["MonthlyCharges"] - 70) / 10 for row in rows]
    weights, scores = fit(rows, categories, [changed, bills])
    baseline = [score for score, has_new_value in zip(scores, changed) if not has_new_value]
    return (mean(probability(score) for score in baseline),
            mean(probability(score + weights[1]) for score in baseline))


def free_support(rows):
    eligible = [row for row in rows if row["contract"] == "Month_to_month"
                and 0 <= int(row["tenure"]) <= 12 and row["techSupport"] in ("Yes", "No")]
    before, after = churn_comparison(eligible, "techSupport", "Yes")
    count = sum(row["techSupport"] == "No" for row in eligible)
    direction = "lower" if after <= before else "higher"
    print("How much could free tech support reduce churn in the first year?")
    print(f"  For {count:,} month-to-month internet customers without tech support, estimated")
    print(f"  churn goes from {before:.1%} to {after:.1%} if everyone adds it at the same bill,")
    print(f"  or {abs(before - after) * 100:.1f} percentage points {direction}.")


def one_year_contract(rows):
    segments = defaultdict(list)
    for row in rows:
        if row["contract"] in ("Month_to_month", "One_year"):
            segments[row["tenure_band"], row["internetService"]].append(row)

    ranked = []
    for (tenure, internet), segment in segments.items():
        monthly = sum(row["contract"] == "Month_to_month" for row in segment)
        annual = len(segment) - monthly
        before, after = churn_comparison(segment, "contract", "One_year")
        label = f"{tenure}, {internet if internet != 'No' else 'no internet'}"
        ranked.append(((before - after) * 100, label.replace("_", " "),
                       monthly, annual, before, after))

    print("\nWho could see the biggest churn drop from switching to a one-year contract?")
    drop, label, _, annual, _, _ = max(ranked)
    print(f"  {label} has the largest estimated drop ({drop:.1f} percentage points).")
    print(f"  That comparison uses {annual:,} one-year customers, so treat the ranking as tentative.")
    print("  The estimates assume customers switch and show the contract change at")
    print("  the same monthly bill. The data do not show discount uptake or impact.")
    print(f"  {'Segment':<34} {'Monthly':>8} {'Annual*':>8} {'Before':>8} {'After':>8} {'Drop (pp)':>10}")
    for drop, label, monthly, annual, before, after in sorted(ranked, reverse=True):
        print(f"  {label:<34} {monthly:>8,} {annual:>8,} {before:>8.1%} "
              f"{after:>8.1%} {drop:>10.1f}")
    print("  *Annual counts show how many one-year customers inform each comparison.")


def main():
    required = (*SERVICES, *CONTEXT, "tenure", "MonthlyCharges")
    rows = [dict(row, tenure_band=tenure_group(int(row["tenure"])))
            for row in read_moot(DATA) if row["churn"] in ("Yes", "No")
            and all(row[name] is not None for name in required)]
    free_support(rows)
    one_year_contract(rows)
    print("\nThese estimates compare customers with similar bills, services, billing")
    print("setup and demographics. A randomized offer test would measure how much")
    print("churn each promotion actually prevents.")


if __name__ == "__main__":
    main()
