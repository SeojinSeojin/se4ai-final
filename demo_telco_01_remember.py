"""Summarize observed churn and the customers who stayed."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import read_customers


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ADD_ONS = {
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}
GROUP_FIELDS = {
    "contract": "Contract",
    "internetService": "Internet",
    "paymentMethod": "Payment",
    "paperlessBilling": "Paperless billing",
    "phoneService": "Phone service",
    "multipleLines": "Multiple lines",
    **ADD_ONS,
}


def display(value):
    return value.replace("_", " ")


def tenure_group(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def print_churn(rows):
    print("1. Which groups have the highest churn rates in this snapshot?")
    churned = sum(row["churn"] == "Yes" for row in rows)
    print(f"Overall, {churned:,} of {len(rows):,} customers left "
          f"({churned / len(rows):.1%}).")
    groups = defaultdict(Counter)
    for row in rows:
        for field, label in GROUP_FIELDS.items():
            value = row[field]
            if value not in {None, "No_internet_service", "No_phone_service"}:
                groups[label, display(value)][row["churn"]] += 1
        if row["tenure"] is not None:
            groups["Tenure", tenure_group(int(row["tenure"]))][row["churn"]] += 1

    rates = sorted(
        ((counts["Yes"] / sum(counts.values()), counts["Yes"],
          sum(counts.values()), field, value)
         for (field, value), counts in groups.items()),
        reverse=True,
    )
    print("Highest rates across contract, tenure, billing and service groups.")
    print("Customers can appear in several groups.")
    for rate, left, total, field, value in rates[:8]:
        print(f"  {field} — {value}: {rate:.1%} ({left:,} of {total:,} left)")


def print_loyal(rows):
    loyal = [row for row in rows if row["churn"] == "No"]
    print("\n2. What does a typical loyal customer look like?")
    print(f"Here, loyal means the customer stayed in this snapshot ({len(loyal):,} customers).")
    tenures = [int(row["tenure"]) for row in loyal if row["tenure"] is not None]
    print(f"  Median time as a customer: {median(tenures):g} months.")
    for field in ("contract", "phoneService", "multipleLines", "internetService"):
        counts = Counter(
            row[field] for row in loyal
            if row[field] is not None and row[field] != "No_phone_service"
        )
        value, count = counts.most_common(1)[0]
        label = GROUP_FIELDS[field]
        if field == "multipleLines":
            label += " among phone subscribers"
        print(f"  {label}: {display(value)} is most common "
              f"({count / sum(counts.values()):.1%}).")

    print("  Among internet subscribers who stayed, the share with each add-on was:")
    for field, label in ADD_ONS.items():
        counts = Counter(row[field] for row in loyal if row[field] in {"Yes", "No"})
        print(f"    {label}: {counts['Yes'] / sum(counts.values()):.1%}")


def main():
    rows = [row for _, row in read_customers(DATA) if row["churn"] in {"Yes", "No"}]
    print_churn(rows)
    print_loyal(rows)


if __name__ == "__main__":
    main()
