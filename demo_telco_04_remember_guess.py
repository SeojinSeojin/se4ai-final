"""Find high-bill retention prospects and estimate churn for an example signup."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles

import ezr
from demo_telco_01_remember import readable, tenure_band
from demo_telco_03_remember import churn_rate, churn_summary


EXAMPLE = {
    "contract": "Month_to_month",
    "tenure": 1,
    "internetService": "Fiber_optic",
    "MonthlyCharges-": 90.00,
}


def segment(row, cutoff):
    return (row["contract"], tenure_band(row["tenure"]), row["internetService"],
            row["MonthlyCharges-"] >= cutoff)


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    customers = [dict(zip(names, values)) for values in source]
    billed = [row for row in customers if row["MonthlyCharges-"] != "?"]
    cutoff = quantiles([row["MonthlyCharges-"] for row in billed],
                       n=4, method="inclusive")[2]

    groups = defaultdict(Counter)
    for row in billed:
        key = segment(row, cutoff)
        if "?" not in key and row["churn"] in ("Yes", "No"):
            groups[key][row["churn"]] += 1

    prospects = []
    for row in billed:
        key = segment(row, cutoff)
        counts = groups.get(key, {})
        if key[-1] and row["churn"] == "No" and sum(counts.values()) > 30:
            # Leave the prospect's own outcome out of their comparison group.
            peers = counts.copy()
            peers["No"] -= 1
            charge = row["MonthlyCharges-"]
            prospects.append((charge * churn_rate(peers), charge, row, peers))

    print("Which high-paying customers should we contact first?")
    print(f"Among customers recorded as staying who paid at least ${cutoff:,.2f} per month "
          "(the top quarter, including ties), here are the first five to review.")
    print("The ranking multiplies the monthly bill by the share who left among at least "
          "30 other high-bill customers with the same contract, tenure band and internet service.")
    for _, charge, row, peers in sorted(prospects, key=lambda item: item[:2], reverse=True)[:5]:
        contract, tenure, internet, _ = segment(row, cutoff)
        print(f"  {row['customerID']} — ${charge:,.2f}/month — {readable(contract)}, "
              f"{tenure}, {readable(internet)} — {churn_summary(peers)} among peers")
    if not prospects:
        print("  No customers had enough comparable records.")

    print("\nHow likely is a new customer to leave in the next year?")
    print("Example signup assumed for this demo: month-to-month fiber internet, "
          "one month of service, $90.00 per month.")
    counts = groups.get(segment(EXAMPLE, cutoff))
    if counts:
        print(f"  Among comparable customers in the file, {churn_summary(counts)}.")
    else:
        print("  There were no comparable customers with a recorded outcome.")
    print("The file supplies a churn flag without 12 months of follow-up from signup, "
          "so an annual probability cannot be estimated from it.")


if __name__ == "__main__":
    main()
