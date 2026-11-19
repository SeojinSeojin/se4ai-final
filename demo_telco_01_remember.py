"""Describe churn and retained customers in the Telco data snapshot."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP = 100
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


def display(value):
    return str(value).replace("_", " ")


def tenure_group(months):
    if months < 12:
        return "Under 12 months"
    if months < 24:
        return "12–23 months"
    return "24+ months"


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col.at for col in table.cols.values()}
    churn_at = columns["churn"]
    tenure_at = columns["tenure"]
    contract_at = columns["contract"]
    known = [row for row in table.rows if row[churn_at] in ("Yes", "No")]
    retained = [row for row in known if row[churn_at] == "No"]

    if not known:
        print("No customers with a recorded churn outcome.")
        return

    print("1. Which groups have the highest churn rates?")
    print(f"In this data snapshot, {len(known) - len(retained):,} of {len(known):,} "
          f"customers left ({1 - len(retained) / len(known):.1%}).")

    dimensions = {
        "contract": "Contract",
        "internetService": "Internet service",
        "paymentMethod": "Payment method",
        **SERVICES,
    }
    groups = defaultdict(lambda: ezr.Sym("churn"))
    for row in known:
        outcome = row[churn_at]
        for field, label in dimensions.items():
            value = row[columns[field]]
            if value != "?":
                ezr.add(groups[f"{label} = {display(value)}"], outcome)
        if row[tenure_at] != "?":
            band = tenure_group(row[tenure_at])
            ezr.add(groups[f"Tenure = {band}"], outcome)
            if row[contract_at] != "?":
                ezr.add(groups[f"{display(row[contract_at])} contract, {band.lower()}"],
                        outcome)

    ranked = []
    for label, counts in groups.items():
        if counts.n >= MIN_GROUP:
            left = counts.has.get("Yes", 0)
            ranked.append((left / counts.n, left, counts.n, label))
    ranked.sort(key=lambda group: (-group[0], -group[1], group[3]))
    print(f"Highest rates among groups of at least {MIN_GROUP} customers. "
          "Groups overlap.")
    for rate, left, total, label in ranked[:8]:
        print(f"  {label} — {rate:.1%} ({left:,} of {total:,} left)")

    print("\n2. What does a typical loyal customer look like?")
    print(f"Here, loyal means still with the company in the snapshot ({len(retained):,} customers).")
    if not retained:
        return

    profile = ezr.clone(table, retained)
    tenures = [row[tenure_at] for row in retained if row[tenure_at] != "?"]
    if tenures:
        print(f"  Tenure — {median(tenures):g} months (median).")
    for field, label in (("contract", "Contract"), ("internetService", "Internet service")):
        col = profile.cols[columns[field]]
        if col.n:
            common = ezr.mid(col)
            print(f"  {label} — {display(common)} is most common ({col.has[common] / col.n:.1%}).")

    print("  Share of retained customers with each service, among recorded answers:")
    for field, label in SERVICES.items():
        col = profile.cols[columns[field]]
        if col.n:
            print(f"    {label} — {col.has.get('Yes', 0) / col.n:.1%}")


if __name__ == "__main__":
    main()
