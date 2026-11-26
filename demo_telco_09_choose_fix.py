"""Compare two retention offers using the historical Telco churn snapshot."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {0.0: "Non-seniors", 1.0: "Senior citizens"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {
        "Yes": "Customers with dependents",
        "No": "Customers without dependents",
    },
}


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            customer = {}
            for header, raw in row.items():
                if header.endswith("X"):
                    continue
                value = (raw or "").strip()
                name = header.rstrip("+-")
                if value in {"", "?"}:
                    customer[name] = None
                elif header[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            if customer["churn"] in {"Yes", "No"}:
                yield customer


def recommend_discount(customers):
    segments = defaultdict(list)
    for customer in customers:
        bill = customer["MonthlyCharges"]
        if bill is None or bill <= 0:
            continue
        for field, labels in DEMOGRAPHICS.items():
            label = labels.get(customer[field])
            if label is not None:
                segments[label].append((bill, customer["churn"] == "Yes"))

    def revenue_at_risk_share(segment):
        return sum(bill for bill, churned in segment if churned) / sum(
            bill for bill, _ in segment
        )

    label = max(segments, key=lambda name: revenue_at_risk_share(segments[name]))
    segment = segments[label]
    total_bills = sum(bill for bill, _ in segment)
    lost_bills = sum(bill for bill, churned in segment if churned)
    churn_rate = mean(churned for _, churned in segment)
    # A saved customer brings in 90% of their bill. A customer who would
    # stay anyway costs 10% of their bill in forgone revenue.
    break_even = DISCOUNT * (total_bills - lost_bills) / ((1 - DISCOUNT) * lost_bills)

    print("10% monthly discount")
    print(f"Target {label.lower()} first. In the sample, {churn_rate:.1%} of this "
          f"group churned ({len(segment):,} customers).")
    print(f"If the discount saves the same share of otherwise-lost bills in each "
          f"demographic, this group offers the most revenue at risk per discount "
          f"dollar across gender, senior status, partner status and dependent status. "
          f"Churners accounted for {lost_bills / total_bills:.1%} of its monthly bills.")
    print(f"At the sample's size and prices, discounting every bill in this group "
          f"would cost ${DISCOUNT * total_bills:,.0f} per month. On a one-month "
          f"revenue basis, the offer breaks even if it saves {break_even:.1%} "
          f"of the monthly revenue that would otherwise be lost in this group, "
          f"before service costs. The data contain no discount outcomes.")


def evaluate_senior_offer(customers):
    groups = {"No": Counter(), "Yes": Counter()}
    strata = defaultdict(lambda: {"No": Counter(), "Yes": Counter()})
    for customer in customers:
        lines = customer["multipleLines"]
        if (customer["SeniorCitizen"] != 1 or customer["phoneService"] != "Yes"
                or lines not in groups):
            continue
        outcome = customer["churn"]
        groups[lines][outcome] += 1
        if any(customer[field] is None for field in ("contract", "internetService", "tenure")):
            continue
        # Tenure is stored as a symbolic field but represents months.
        months = int(customer["tenure"])
        tenure_band = "0–12" if months <= 12 else "13–24" if months <= 24 else "25+"
        key = (customer["contract"], customer["internetService"], tenure_band)
        strata[key][lines][outcome] += 1

    def churn_rate(counts):
        return counts["Yes"] / sum(counts.values())

    # Weight both rates to the mix of one-line seniors in comparable groups.
    comparable = 0
    weighted_rates = Counter()
    for group in strata.values():
        eligible = sum(group["No"].values())
        if eligible and group["Yes"]:
            comparable += eligible
            for lines, counts in group.items():
                weighted_rates[lines] += eligible * churn_rate(counts)

    print("\nFree additional line for senior citizens")
    print(f"Historically, {churn_rate(groups['No']):.1%} of seniors with one line "
          f"churned ({sum(groups['No'].values()):,} customers), compared with "
          f"{churn_rate(groups['Yes']):.1%} of seniors with multiple lines "
          f"({sum(groups['Yes'].values()):,} customers).")
    if comparable:
        one_line = weighted_rates["No"] / comparable
        multiple = weighted_rates["Yes"] / comparable
        print(f"Comparing customers with similar tenure, contract and internet service "
              f"covers {comparable:,} of {sum(groups['No'].values()):,} one-line seniors. "
              f"In that comparison, churn was {one_line:.1%} with one line and "
              f"{multiple:.1%} with multiple lines "
              f"({100 * abs(multiple - one_line):.1f} percentage points "
              f"{'higher' if multiple >= one_line else 'lower'} with multiple lines).")
    print("The churn improvement from giving away a line is unknown. Customers "
          "chose their existing plans, and the data contain no free-line offer "
          "outcomes. A small randomized pilot among seniors with one line would "
          "measure the change in churn from making the offer.")


if __name__ == "__main__":
    customers = list(read_customers())
    recommend_discount(customers)
    evaluate_senior_offer(customers)
