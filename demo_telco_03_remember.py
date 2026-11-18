"""Compare churn by number of phone lines and find low-priority customers."""

from collections import Counter, defaultdict

from demo_telco_02_remember import DATA, MONTHLY, display, read_customers


def print_line_churn(rows):
    print("1. Are customers with more phone lines less likely to leave?")
    groups = defaultdict(Counter)
    for row in rows:
        groups[row["multipleLines"]][row["churn"]] += 1

    rates = {}
    for value, label in (("No", "One line"), ("Yes", "Multiple lines")):
        counts = groups[value]
        total = sum(counts.values())
        if total:
            rates[value] = counts["Yes"] / total
            print(f"  {label} — {rates[value]:.1%} left ({counts['Yes']:,} of {total:,}).")
        else:
            print(f"  {label} — no records.")

    if len(rates) == 2:
        difference = (rates["Yes"] - rates["No"]) * 100
        if difference == 0:
            print("  Both groups left at the same rate in this snapshot.")
        else:
            answer, direction = ("No", "higher") if difference > 0 else ("Yes", "lower")
            print(f"  {answer}. The observed rate for multiple lines was "
                  f"{abs(difference):.1f} percentage points {direction}.")
    print("  The comparison covers phone subscribers and uses recorded departures.")


def print_low_priority(rows):
    print("\n2. Which customers are lowest priority for retention promotions?")
    bills = sorted(row[MONTHLY] for row in rows if row[MONTHLY] is not None)
    if not bills:
        print("  No monthly bills were recorded.")
        return

    cutoff = bills[(len(bills) - 1) // 4]
    print(f"  Start with bills of ${cutoff:,.2f} a month or less, the lowest quarter "
          "of recorded bills including ties.")
    print("  Compare groups by contract and internet service. Look for groups with "
          "at least 50 customers and a departure rate of 2% or less.")
    groups = defaultdict(Counter)
    for row in rows:
        bill, contract, internet = row[MONTHLY], row["contract"], row["internetService"]
        if bill is not None and bill <= cutoff and contract and internet:
            groups[contract, internet][row["churn"]] += 1

    candidates = []
    for (contract, internet), counts in groups.items():
        total = sum(counts.values())
        left = counts["Yes"]
        if total >= 50 and left / total <= 0.02:
            candidates.append((left / total, contract, internet, left, total))

    for rate, contract, internet, left, total in sorted(candidates):
        service = "no internet service" if internet == "No" else f"{display(internet)} internet"
        print(f"  {display(contract).capitalize()} contract with {service} — "
              f"{rate:.1%} left ({left:,} of {total:,}).")
    if not candidates:
        print("  No groups met both criteria.")


def main():
    rows = [row for _, row in read_customers(DATA) if row["churn"] in {"Yes", "No"}]
    print_line_churn(rows)
    print_low_priority(rows)


if __name__ == "__main__":
    main()
