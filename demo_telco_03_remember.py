"""Compare churn by phone lines and identify low-priority promotion groups."""

from collections import Counter, defaultdict
from statistics import quantiles

from demo_marketing_01_remember import load_moot
from demo_telco_01_remember import DATA, tenure_group


def print_line_churn(customers):
    print("Are customers with more lines less likely to switch?")
    groups = defaultdict(Counter)
    for row in customers:
        groups[row.get("multipleLines")][row["churn"]] += 1

    rates = {}
    for value, label in (("No", "One line"), ("Yes", "Multiple lines"),
                         ("No_phone_service", "No phone service")):
        counts = groups[value]
        left, total = counts["Yes"], sum(counts.values())
        if total:
            rates[value] = left / total
            print(f"- {label} — {left:,} of {total:,} left ({rates[value]:.1%}).")

    if "No" in rates and "Yes" in rates:
        if rates["Yes"] < rates["No"]:
            print("Yes. Customers with multiple lines left less often in this dataset.")
        else:
            print("No. Customers with multiple lines did not leave less often "
                  "than those with one line in this dataset.")
    print("The data records whether customers left and groups phone lines as one or multiple.")


def print_low_priority(customers):
    print("\nWhich customers are lowest priority for retention promotions?")
    bill_field = "MonthlyCharges-"
    bills = [row[bill_field] for row in customers if bill_field in row]
    if len(bills) < 2:
        print("Too few customers have a recorded monthly bill to compare.")
        return

    cutoff = quantiles(bills, n=4, method="inclusive")[0]
    groups = defaultdict(Counter)
    for row in customers:
        contract = row.get("contract")
        if row.get(bill_field, float("inf")) <= cutoff and contract and "tenure" in row:
            groups[contract, tenure_group(row["tenure"])][row["churn"]] += 1

    print(f"Start with customers billed ${cutoff:,.2f} a month or less "
          "(the bottom quarter of recorded bills, including ties).")
    print("Among those customers, give paid promotions lowest priority in the groups below. "
          "Each had at least 30 customers and fewer than 5% left.")
    terms = {"One_year": "One-year", "Two_year": "Two-year", "Month_to_month": "Month-to-month"}
    qualifying = []
    for (contract, tenure), counts in groups.items():
        left, total = counts["Yes"], sum(counts.values())
        if total >= 30 and left / total < 0.05:
            qualifying.append((left / total, -total, contract, tenure, left))

    for rate, negative_total, contract, tenure, left in sorted(qualifying):
        label = terms.get(contract, contract.replace("_", " "))
        print(f"- {label} contract, {tenure} as a customer — "
              f"{left:,} of {-negative_total:,} left ({rate:.1%}).")
    if not qualifying:
        print("No groups met both cutoffs.")


def main():
    customers = [row for _, row in load_moot(DATA) if row.get("churn") in ("Yes", "No")]
    print_line_churn(customers)
    print_low_priority(customers)


if __name__ == "__main__":
    main()
