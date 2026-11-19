"""Compare churn by phone-line status and find low-priority promotion groups."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles

import ezr
from demo_telco_01_remember import readable


def churn_rate(counts):
    return counts["Yes"] / sum(counts.values())


def churn_summary(counts):
    if not counts:
        return "No records"
    return f"{churn_rate(counts):.1%} ({counts['Yes']:,} of {sum(counts.values()):,} left)"


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = next(source)
    lines = defaultdict(Counter)
    billed = []
    for values in source:
        row = dict(zip(columns, values))
        outcome = row["churn"]
        if outcome in ("Yes", "No"):
            lines[row["multipleLines"]][outcome] += 1
            if row["MonthlyCharges-"] != "?":
                billed.append(row)

    print("Are customers with multiple phone lines less likely to leave?")
    single, multiple = lines["No"], lines["Yes"]
    for label, counts in (
        ("One phone line", single),
        ("Multiple phone lines", multiple),
        ("No phone service", lines["No_phone_service"]),
    ):
        print(f"  {label} — {churn_summary(counts)}")
    if single and multiple:
        difference = 100 * (churn_rate(multiple) - churn_rate(single))
        if difference:
            direction = "higher" if difference > 0 else "lower"
            answer = "No" if difference > 0 else "Yes"
            print(f"{answer}. The observed rate for multiple lines was "
                  f"{abs(difference):.1f} percentage points {direction}.")
        else:
            print("The two groups left at the same rate.")

    print("\nWhich customers should be lowest priority for promotions?")
    if len(billed) < 2:
        print("Too few customers have both a recorded bill and a churn outcome.")
        return

    cutoff = quantiles([row["MonthlyCharges-"] for row in billed],
                       n=4, method="inclusive")[0]
    groups = defaultdict(Counter)
    for row in billed:
        segment = row["contract"], row["internetService"]
        if row["MonthlyCharges-"] <= cutoff and "?" not in segment:
            groups[segment][row["churn"]] += 1

    print(f"Look at customers paying ${cutoff:.2f} a month or less "
          "(the lowest quarter of recorded bills among customers with known outcomes).")
    print("Within that bill range, look for contract and internet groups with at "
          "least 30 customers and an observed churn rate of 5% or less.")
    eligible = [(segment, counts) for segment, counts in groups.items()
                if sum(counts.values()) >= 30 and churn_rate(counts) <= 0.05]
    if not eligible:
        print("No groups met both thresholds.")
    for (contract, internet), counts in sorted(eligible, key=lambda item: churn_rate(item[1])):
        service = "no internet service" if internet == "No" else f"{readable(internet)} internet"
        print(f"  {readable(contract)} contract, {service} — {churn_summary(counts)}")


if __name__ == "__main__":
    main()
