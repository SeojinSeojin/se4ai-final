"""Summarize observed churn and describe customers who stayed."""
from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
GROUP_FIELDS = {
    "contract": "Contract",
    "paymentMethod": "Payment method",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "techSupport": "Tech support",
    "paperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
}
SERVICE_FIELDS = {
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


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def report_churn(rows, columns):
    groups = defaultdict(ezr.Sym)
    churn_at = columns["churn"].at
    for row in rows:
        outcome = row[churn_at]
        for field, label in GROUP_FIELDS.items():
            value = row[columns[field].at]
            if value != "?":
                if field == "SeniorCitizen":
                    value = "Yes" if value == 1 else "No"
                ezr.add(groups[label, display(value)], outcome)
        months = row[columns["tenure"].at]
        if months != "?":
            ezr.add(groups["Tenure", tenure_band(months)], outcome)

    total_churned = sum(row[churn_at] == "Yes" for row in rows)
    print("Which groups have the highest churn rates?")
    print(f"Overall, {total_churned:,} of {len(rows):,} customers left "
          f"({total_churned / len(rows):.1%}) in the supplied snapshot.")
    print(f"Highest rates among the groups examined with at least "
          f"{MIN_GROUP_SIZE} customers:")
    ranked = []
    for (label, value), outcomes in groups.items():
        if outcomes.n >= MIN_GROUP_SIZE:
            left = outcomes.has.get("Yes", 0)
            ranked.append((left / outcomes.n, left, outcomes.n, label, value))
    for rate, left, size, label, value in sorted(ranked, reverse=True)[:8]:
        print(f"  {label} — {value}: {rate:.1%} ({left:,} of {size:,} left)")
    print("Customers can appear in several groups.")


def report_loyal(table, stayed, columns):
    print("\nWhat does a typical customer who stayed look like?")
    print(f"This profile describes the {len(stayed):,} customers marked as staying.")
    profile = ezr.clone(table, stayed)
    contract = profile.cols[columns["contract"].at]
    common_contract = ezr.mid(contract)
    if contract.n:
        share = contract.has[common_contract] / contract.n
        print(f"  Contract: {display(common_contract)} was most common ({share:.1%}).")

    tenure_at = columns["tenure"].at
    months = [row[tenure_at] for row in stayed if row[tenure_at] != "?"]
    if months:
        print(f"  Tenure: {median(months):g} months at the midpoint.")

    internet = profile.cols[columns["internetService"].at]
    if internet.n:
        mix = ", ".join(
            f"{display(value)} {count / internet.n:.1%}"
            for value, count in sorted(internet.has.items(), key=lambda item: -item[1])
        )
        print(f"  Internet service: {mix}.")
    print("  Share using each service among customers eligible for it "
          "(e.g., internet customers for online security):")
    for field, label in SERVICE_FIELDS.items():
        service = profile.cols[columns[field].at]
        yes = service.has.get("Yes", 0)
        eligible = yes + service.has.get("No", 0)
        if eligible:
            print(f"    {label}: {yes / eligible:.1%}")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {column.txt: column for column in table.cols.values()}
    churn_at = columns["churn"].at
    known = [row for row in table.rows if row[churn_at] in ("Yes", "No")]
    stayed = [row for row in known if row[churn_at] == "No"]
    report_churn(known, columns)
    report_loyal(table, stayed, columns)


if __name__ == "__main__":
    main()
