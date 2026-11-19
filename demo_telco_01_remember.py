"""Describe recorded churn and the customers who stayed."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUPS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
}
SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]
    customers = [row for row in customers if row["churn"] in ("Yes", "No")]
    if not customers:
        print("No customers have a recorded churn status.")
        return

    groups = defaultdict(ezr.Num)
    overall = ezr.Num()
    stayed = []
    for row in customers:
        left = row["churn"] == "Yes"
        ezr.add(overall, left)
        if not left:
            stayed.append(row)
        for field, label in GROUPS.items():
            if row[field] != "?":
                ezr.add(groups[label, row[field]], left)
        if row["tenure"] != "?":
            months = row["tenure"]
            band = "0–12 months" if months <= 12 else (
                "13–24 months" if months <= 24 else "25+ months"
            )
            ezr.add(groups["Tenure", band], left)

    print("Which groups have the highest recorded churn?")
    print(f"Overall, {ezr.mid(overall):.1%} of {overall.n:,} customers left in this snapshot.")
    print("Top five among contract, tenure, internet, payment, tech support and online security groups.")
    print("Customers can appear in more than one group.")
    ranked = sorted(groups.items(), key=lambda item: ezr.mid(item[1]), reverse=True)
    for (label, value), churn in ranked[:5]:
        rate = ezr.mid(churn)
        print(f"  {label} — {value.replace('_', ' ')}: {rate:.1%} "
              f"({round(rate * churn.n):,} of {churn.n:,} left)")

    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the customer was recorded as staying ({len(stayed):,} customers).")
    if not stayed:
        return
    for field in ("contract", "internetService"):
        summary = ezr.adds((row[field] for row in stayed), ezr.Sym())
        if summary.n:
            common = ezr.mid(summary)
            print(f"  Most common {GROUPS[field].lower()}: {common.replace('_', ' ')} "
                  f"({summary.has[common] / summary.n:.0%}).")
    tenure = [row["tenure"] for row in stayed if row["tenure"] != "?"]
    if tenure:
        print(f"  Median time as a customer: {median(tenure):g} months.")
    print("  Share of customers who stayed with each service (where recorded):")
    for field, label in SERVICES.items():
        summary = ezr.adds(
            row[field] == "Yes" for row in stayed if row[field] != "?"
        )
        if summary.n:
            print(f"    {label}: {ezr.mid(summary):.0%}")


if __name__ == "__main__":
    main()
