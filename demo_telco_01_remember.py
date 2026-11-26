"""Summarize observed churn and describe customers who stayed."""
import csv
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
GROUP_FIELDS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "SeniorCitizen": "Senior citizen",
    "paperlessBilling": "Paperless billing",
    "partner": "Partner",
    "dependents": "Dependents",
    "phoneService": "Phone service",
    "multipleLines": "Multiple lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
    "gender": "Gender",
}
ADD_ONS = (
    "onlineSecurity", "onlineBackup", "deviceProtection",
    "techSupport", "streamingTV", "streamingMovies",
)


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        headers = {
            header: header.rstrip("+-")
            for header in reader.fieldnames
            if not header.endswith("X")
        }
        for row in reader:
            customer = {}
            for header, name in headers.items():
                value = row[header].strip()
                if value not in {"", "?"}:
                    customer[name] = float(value) if header[0].isupper() else value
            if customer.get("churn") in {"Yes", "No"}:
                # The file stores tenure as a label, but it represents months.
                if "tenure" in customer:
                    customer["tenure"] = int(customer["tenure"])
                yield customer


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def display_value(field, value):
    if field == "SeniorCitizen":
        return "Yes" if value == 1 else "No"
    if value == "No" and field == "internetService":
        return "No internet service"
    return str(value).replace("_", " ")


def show_churn(customers):
    churned = sum(customer["churn"] == "Yes" for customer in customers)
    print("Which groups have the highest churn rates?")
    print(f"Overall, {churned:,} of {len(customers):,} customers left "
          f"({churned / len(customers):.1%}) in the dataset.")
    totals = Counter()
    departures = Counter()
    for customer in customers:
        groups = [(label, display_value(field, customer[field]))
                  for field, label in GROUP_FIELDS.items() if field in customer]
        if "tenure" in customer:
            groups.append(("Tenure", tenure_band(customer["tenure"])))
        for group in groups:
            totals[group] += 1
            departures[group] += customer["churn"] == "Yes"

    ranked = sorted(
        (group for group in totals if totals[group] >= MIN_GROUP_SIZE),
        key=lambda group: (-departures[group] / totals[group], -totals[group], group),
    )
    print(f"Highest rates among groups with at least {MIN_GROUP_SIZE} customers "
          "(groups can overlap):")
    for label, value in ranked[:8]:
        group = (label, value)
        left, total = departures[group], totals[group]
        print(f"  {label}, {value}: {left / total:.1%} ({left:,} of {total:,} left)")


def show_most_common(customers, field):
    counts = Counter(customer[field] for customer in customers if field in customer)
    if counts:
        value, count = counts.most_common(1)[0]
        print(f"  {GROUP_FIELDS[field]}: {display_value(field, value)} "
              f"({count / sum(counts.values()):.1%}).")


def show_loyal_profile(customers):
    stayed = [customer for customer in customers if customer["churn"] == "No"]
    print("\nWhat does a typical customer who stayed look like?")
    print(f"Among the {len(stayed):,} customers recorded as staying:")
    show_most_common(stayed, "contract")
    months = [customer["tenure"] for customer in stayed if "tenure" in customer]
    if months:
        print(f"  Median tenure: {median(months):g} months.")
    show_most_common(stayed, "phoneService")
    show_most_common(stayed, "internetService")
    internet = [customer for customer in stayed
                if customer.get("internetService") in {"DSL", "Fiber_optic"}]
    if internet:
        print("  Internet add-ons among customers who stayed and had internet:")
        for field in ADD_ONS:
            counts = Counter(customer[field] for customer in internet if field in customer)
            if counts:
                print(f"    {GROUP_FIELDS[field]}: {counts['Yes'] / sum(counts.values()):.1%} had it.")
    print("These figures describe each trait separately.")


def main():
    customers = list(read_customers())
    show_churn(customers)
    show_loyal_profile(customers)


if __name__ == "__main__":
    main()
