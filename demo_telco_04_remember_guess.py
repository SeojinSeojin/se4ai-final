"""Rank retention outreach and estimate churn from historical customer cohorts."""

import csv
from collections import Counter
from pathlib import Path
from statistics import quantiles


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
EXAMPLE = {"tenure": "0", "contract": "Month_to_month", "internetService": "Fiber_optic"}
MIN_COHORT = 30


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [
            (header, header.rstrip("+-"), header[0].isupper())
            for header in reader.fieldnames
            if not header.endswith("X")
        ]
        customers = []
        for raw in reader:
            row = {}
            for header, name, numeric in columns:
                value = raw[header].strip()
                if value in {"", "?"}:
                    row[name] = None
                else:
                    row[name] = float(value) if numeric else value
            customers.append(row)
    return customers


def cohort_keys(customer):
    # The source stores tenure as symbolic text. Group those values by months
    # of service so a new signup can be compared with other recent signups.
    tenure = customer["tenure"]
    months = int(tenure) if tenure is not None else None
    if months is None:
        band = None
    elif months <= 3:
        band = "0–3 months"
    elif months <= 12:
        band = "4–12 months"
    else:
        band = "over 12 months"

    contract = customer["contract"]
    internet = customer["internetService"]
    if contract and band and internet:
        yield contract, band, internet
    if contract and band:
        yield contract, band
    if contract:
        yield (contract,)
    yield ()


def churn_estimate(customer, totals, departures, in_history=False):
    for key in cohort_keys(customer):
        count = totals[key] - int(in_history)
        left = departures[key] - int(in_history and customer["churn"] == "Yes")
        if count >= MIN_COHORT or not key:
            return left / count, left, count, key


def main():
    history = [row for row in load_customers() if row["churn"] in {"Yes", "No"}]
    totals = Counter()
    departures = Counter()
    for row in history:
        for key in cohort_keys(row):
            totals[key] += 1
            departures[key] += int(row["churn"] == "Yes")

    baseline = departures[()] / totals[()]
    active = [
        row for row in history
        if row["churn"] == "No" and row["MonthlyCharges"] is not None
    ]
    high_bill = quantiles([row["MonthlyCharges"] for row in active], n=4)[2]
    prospects = []
    for row in active:
        bill = row["MonthlyCharges"]
        if bill < high_bill:
            continue
        risk, _, count, _ = churn_estimate(row, totals, departures, in_history=True)
        if risk > baseline:
            prospects.append((bill * risk, row["customerID"], bill, risk, count))
    prospects.sort(key=lambda item: (-item[0], item[1]))

    print("Which high-paying customers should we contact first?")
    print(f"Among customers listed as staying, {len(prospects):,} pay at least")
    print(f"${high_bill:.2f}/month (the top-quarter cutoff) and have estimated churn")
    print(f"above the overall historical rate of {baseline:.1%}.")
    print("Start with these accounts, ranked by monthly bill × estimated churn risk.")
    print("Each risk estimate comes from similar accounts, excluding that customer.")
    print(f"{'Customer ID':<15} {'Monthly bill':>12} {'Churn risk':>12} {'Peers':>7}")
    for _, customer_id, bill, risk, count in prospects[:10]:
        monthly_bill = f"${bill:.2f}"
        print(f"{customer_id:<15} {monthly_bill:>12} {risk:>12.1%} {count:>7,}")

    print("\nHow likely is a new customer to leave in the next year?")
    print("Example signup because no customer profile was supplied.")
    print("The customer just joined on a month-to-month fiber plan.")
    risk, left, count, key = churn_estimate(EXAMPLE, totals, departures)
    cohort = ", ".join(part.replace("_", " ").lower() for part in key)
    print(f"In the historical group ({cohort}), {left:,} of {count:,}")
    print(f"customers were recorded as leaving ({risk:.1%}).")
    print("The CSV gives no dated follow-up over the next 12 months, so a")
    print("12-month probability cannot be estimated from these records.")


if __name__ == "__main__":
    main()
