"""Identify high-bill retention prospects and estimate churn from similar records."""

import csv
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_PEERS = 50
SHORTLIST_SIZE = 10

# The request supplied no new customer's details. Edit this example to score one.
NEW_CUSTOMER = {
    "contract": "Month_to_month",
    "tenure": "2",
    "internetService": "Fiber_optic",
    "MonthlyCharges-": "90.00",
}


def numeric(value):
    return None if value in ("", "?") else float(value)


def cohort_keys(customer):
    contract = customer["contract"]
    internet = customer["internetService"]
    tenure = numeric(customer["tenure"])
    bill = numeric(customer["MonthlyCharges-"])

    # Tenure is stored as a symbolic column in the MOOT header. Convert the
    # recorded month values here specifically to put customers into month bands.
    if tenure is not None:
        tenure_band = sum(tenure >= cutoff for cutoff in (6, 12, 24, 48))
        if contract not in ("", "?"):
            if internet not in ("", "?"):
                if bill is not None:
                    bill_band = sum(bill >= cutoff for cutoff in (40, 70, 100))
                    yield ("contract, tenure, internet service and bill band",
                           contract, tenure_band, internet, bill_band)
                yield ("contract, tenure and internet service",
                       contract, tenure_band, internet)
            yield ("contract and tenure", contract, tenure_band)
    if contract not in ("", "?"):
        yield ("contract", contract)
    yield ("all customers",)


class ChurnHistory:
    def __init__(self, records):
        self.totals = Counter()
        self.departures = Counter()
        for customer in records:
            for key in cohort_keys(customer):
                self.totals[key] += 1
                self.departures[key] += customer["churn"] == "Yes"

    def estimate(self, customer, historical=False):
        for key in cohort_keys(customer):
            # Exclude the account itself when scoring an existing record.
            total = self.totals[key] - historical
            departed = self.departures[key] - (historical and customer["churn"] == "Yes")
            if total >= MIN_PEERS or key == ("all customers",):
                return departed, total, key[0]


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        records = [
            customer for customer in csv.DictReader(source)
            if customer["churn"] in ("Yes", "No")
        ]
    history = ChurnHistory(records)

    retained = []
    for customer in records:
        bill = numeric(customer["MonthlyCharges-"])
        if customer["churn"] == "No" and bill is not None:
            retained.append((bill, customer))
    retained.sort(key=lambda entry: entry[0], reverse=True)
    top_tenth = (len(retained) + 9) // 10
    cutoff = retained[top_tenth - 1][0]

    prospects = []
    for bill, customer in retained:
        if bill < cutoff:
            break
        departed, total, _ = history.estimate(customer, historical=True)
        prospects.append((departed / total, bill, customer["customerID"], departed, total))
    prospects.sort(key=lambda entry: (-entry[0], -entry[1], entry[2]))

    print("Which high-paying customers should John contact first?")
    print(f"Among accounts recorded as still with us, the top 10% by monthly bill")
    print(f"starts at ${cutoff:,.2f}. Here are the {SHORTLIST_SIZE} with the highest")
    print("estimated churn risk in that group. Higher bills break ties.")
    print()
    print(f"{'Customer ID':<16}{'Monthly bill':>13}{'Risk estimate':>16}  Similar accounts that left")
    for risk, bill, customer_id, departed, total in prospects[:SHORTLIST_SIZE]:
        monthly_bill = f"${bill:,.2f}"
        print(f"{customer_id:<16}{monthly_bill:>13}{risk:>16.0%}  {departed} of {total}")

    departed, total, matched_on = history.estimate(NEW_CUSTOMER)
    print()
    print("How likely is a new customer to leave in the next year?")
    contract = NEW_CUSTOMER["contract"].replace("_", " ").lower()
    internet = NEW_CUSTOMER["internetService"].replace("_", " ").lower()
    months = NEW_CUSTOMER["tenure"]
    bill = numeric(NEW_CUSTOMER["MonthlyCharges-"])
    monthly_bill = f"${bill:,.2f}" if bill is not None else "unknown bill"
    print(f"Example profile — {contract} contract, {internet} internet,")
    print(f"{months} months with the company, {monthly_bill} per month.")
    print(f"Estimated churn risk from the available data is {departed / total:.0%}.")
    print(f"{departed} of {total} comparable records show churn, matching on {matched_on}.")
    print("The CSV has no dates or 12-month follow-up. Both risk estimates reflect")
    print("churn recorded in this dataset. A 12-month probability cannot be determined.")


if __name__ == "__main__":
    main()
