"""Prioritize retention outreach and estimate churn from comparable customers."""

import csv
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
# Replace this example with the new customer's profile when it is available.
NEW_CUSTOMER = {
    "contract": "Month_to_month",
    "internetService": "Fiber_optic",
    "tenure": "1",
}
PRIOR_WEIGHT = 20
OUTREACH_LIMIT = 10


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = {
            header.rstrip("+-"): (header, header[0].isupper())
            for header in reader.fieldnames
            if not header.endswith("X")
        }
        for row in reader:
            customer = {}
            for name, (header, numeric) in columns.items():
                value = row[header].strip()
                if value in ("", "?"):
                    customer[name] = None
                else:
                    customer[name] = float(value) if numeric else value
            yield customer


def profile(customer):
    # Despite its lowercase header, tenure contains month counts in this file.
    tenure = customer.get("tenure")
    if tenure is None or tenure in ("", "?"):
        tenure_band = None
    else:
        months = int(tenure)
        tenure_band = sum(months >= cutoff for cutoff in (3, 12, 24))
    return customer.get("contract"), customer.get("internetService"), tenure_band


class ChurnHistory:
    def __init__(self, customers):
        self.size = len(customers)
        self.left = sum(customer["churn"] == "Yes" for customer in customers)
        self.counts = Counter()
        self.departures = Counter()
        for customer in customers:
            key = profile(customer)
            self.counts[key] += 1
            if customer["churn"] == "Yes":
                self.departures[key] += 1

    def estimate(self, customer, *, exclude_self=False):
        key = profile(customer)
        # Outreach candidates all have churn recorded as No. Remove their
        # own record from both the peer count and the overall baseline.
        peer_count = self.counts[key] - int(exclude_self)
        peer_departures = self.departures[key]
        baseline = self.left / (self.size - int(exclude_self))
        risk = (peer_departures + PRIOR_WEIGHT * baseline) / (peer_count + PRIOR_WEIGHT)
        return risk, peer_count, peer_departures


def main():
    customers = [
        customer for customer in read_customers() if customer["churn"] in ("Yes", "No")
    ]
    history = ChurnHistory(customers)
    candidates = [
        customer for customer in customers
        if customer["churn"] == "No" and customer["MonthlyCharges"] is not None
    ]
    charges = sorted(customer["MonthlyCharges"] for customer in candidates)
    high_charge_cutoff = charges[3 * len(charges) // 4]

    ranked = []
    for customer in candidates:
        charge = customer["MonthlyCharges"]
        if charge >= high_charge_cutoff:
            risk, _, _ = history.estimate(customer, exclude_self=True)
            ranked.append((charge * risk, risk, charge, customer["customerID"]))
    ranked.sort(reverse=True)

    print("1. Which high-paying customers should we contact first?")
    print(f"Start with the top quarter of monthly bills ($" f"{high_charge_cutoff:,.2f} or more)")
    print("among customers recorded as staying. The list ranks them by monthly bill")
    print("times estimated churn risk, a way to weigh both factors on a limited budget.")
    print()
    print(f"{'Customer ID':<16}{'Monthly bill':>14}{'Churn estimate':>17}{'Bill x risk':>14}")
    for score, risk, charge, customer_id in ranked[:OUTREACH_LIMIT]:
        print(f"{customer_id:<16}{charge:>14,.2f}{risk:>16.1%}{score:>15,.2f}")

    risk, peers, departures = history.estimate(NEW_CUSTOMER)
    contract = NEW_CUSTOMER["contract"].replace("_", " ").lower()
    internet = NEW_CUSTOMER["internetService"].replace("_", " ").lower()
    tenure = NEW_CUSTOMER["tenure"]
    print("\n2. How likely is the new customer to leave in the next year?")
    print(f"Example profile used because none was supplied: {contract}, {internet} internet,")
    print(f"and {tenure} month(s) of service.")
    print(f"Estimated churn risk over the period captured by the data: {risk:.1%}.")
    print(f"Among {peers:,} customers with the same contract, internet service and")
    print(f"similar tenure, {departures:,} left. The estimate also uses the overall")
    print("churn rate to keep small groups from driving extreme estimates.")
    print("The file records who left but gives no observation dates or follow-up")
    print("period. A next-year probability requires 12 months of follow-up data.")


if __name__ == "__main__":
    main()
