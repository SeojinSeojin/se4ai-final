"""Compare churn by phone line count and find low-cost retention segments."""

from collections import Counter

import ezr
from demo_telco_01_remember import MIN_GROUP_SIZE, readable, tenure_band


DATA = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_MONTHLY_BILL = 25
LOW_CHURN_RATE = 0.05


def churn_summary(left, total):
    if not total:
        return "no records"
    return f"{left / total:.1%} left ({left:,} of {total:,})"


def main():
    source = ezr.csv(DATA)
    columns = {name: index for index, name in enumerate(next(source))}
    lines, bill, contract, tenure, churn = (
        columns[name]
        for name in ("multipleLines", "MonthlyCharges-", "contract", "tenure", "churn")
    )

    line_counts, segment_counts = Counter(), Counter()
    for row in source:
        status = row[churn]
        if status not in ("Yes", "No"):
            continue
        line_counts[row[lines], status] += 1
        monthly_bill = row[bill]
        band = tenure_band(row[tenure])
        if (isinstance(monthly_bill, (int, float)) and monthly_bill <= LOW_MONTHLY_BILL
                and row[contract] != "?" and band != "?"):
            segment_counts[(row[contract], band), status] += 1

    print("Are customers with more phone lines less likely to leave?")
    one_left, many_left = (line_counts[group, "Yes"] for group in ("No", "Yes"))
    one_total = one_left + line_counts["No", "No"]
    many_total = many_left + line_counts["Yes", "No"]
    if one_total and many_total:
        difference = many_left / many_total - one_left / one_total
        answer = "Yes" if difference < 0 else "No"
        print(f"{answer}, based on the observed churn rates in this snapshot.")
    print(f"  One phone line — {churn_summary(one_left, one_total)}.")
    print(f"  Multiple phone lines — {churn_summary(many_left, many_total)}.")
    no_phone_left = line_counts["No_phone_service", "Yes"]
    no_phone_total = no_phone_left + line_counts["No_phone_service", "No"]
    print(f"  No phone service — {churn_summary(no_phone_left, no_phone_total)}.")
    print("The data identifies multiple lines as a group, with no exact line counts.")

    print("\nWhich low-paying customers are the lowest priority for retention promotions?")
    print(f"Among customers paying ${LOW_MONTHLY_BILL}/month or less, these contract and "
          f"tenure groups had at most {LOW_CHURN_RATE:.0%} churn and at least "
          f"{MIN_GROUP_SIZE:,} customers.")
    matches = []
    for segment in {segment for segment, _ in segment_counts}:
        left = segment_counts[segment, "Yes"]
        total = left + segment_counts[segment, "No"]
        if total >= MIN_GROUP_SIZE and left / total <= LOW_CHURN_RATE:
            matches.append((left / total, segment, left, total))
    for _, (term, band), left, total in sorted(matches):
        print(f"  {readable(term)} contract, {band.lower()} as a customer — "
              f"{churn_summary(left, total)}.")
    if not matches:
        print("  No groups met those cutoffs.")
    print("These are historical group rates for prioritizing retention outreach.")


if __name__ == "__main__":
    main()
