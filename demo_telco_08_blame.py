"""Identify the strongest single churn signal and compare internet services."""

from bisect import bisect_right
from collections import Counter, defaultdict
from math import log2

from demo_telco_01_remember import DATA, GROUPS, load_customers
from demo_telco_03_remember import churn_summary
from demo_telco_07_blame import groups_by_account

INTERNET = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet service"}
CONTRACTS = {"Month_to_month": "Month-to-month", "One_year": "One year",
             "Two_year": "Two years"}


def churn_by(customers, key):
    groups = defaultdict(Counter)
    for row in customers:
        groups[key(row)][row["churn"]] += 1
    return groups


def entropy(counts):
    total = sum(counts.values())
    return -sum((count / total) * log2(count / total) for count in counts.values())


def rank_fact(customers, field, baseline):
    values = sorted(row[field] for row in customers if row[field] is not None)
    cuts = (sorted({values[len(values) * quarter // 4] for quarter in (1, 2, 3)})
            if values and field[0].isupper() and len(set(values)) > 4 else [])

    def group(row):
        value = row[field]
        return bisect_right(cuts, value) if cuts and value is not None else value

    groups = churn_by(customers, group)
    remaining = sum(sum(counts.values()) * entropy(counts) for counts in groups.values())
    return baseline - remaining / len(customers), groups


def show_best_fact(customers):
    fields = [field for field in customers[0]
              if field not in {"customerID", "churn"} and not field.endswith("X")]
    baseline = entropy(Counter(row["churn"] for row in customers))
    ranked = [(field, *rank_fact(customers, field, baseline)) for field in fields]
    field, _, groups = max(ranked, key=lambda result: result[1])

    print("1. Which customer fact tells us the most about who leaves?")
    print(f"  {GROUPS.get(field, field.rstrip('+-'))} was the strongest single signal.")
    print("  We ranked each fact by how much it reduced uncertainty about who left.")
    print("  Numeric fields with many values were grouped using quartile cutoffs.")
    for value, counts in sorted(groups.items(), key=lambda item: -item[1]["Yes"] / sum(item[1].values())):
        label = CONTRACTS.get(value, value) if field == "contract" else value
        print(f"  {label} | {churn_summary(counts)}")


def show_internet(customers):
    groups = churn_by(customers, lambda row: row["internetService"])
    print("\n2. Did customers with faster internet leave less often?")
    print("  Fiber customers left more often than DSL customers in these records.")
    for service, label in INTERNET.items():
        print(f"  {label} | {churn_summary(groups[service])}")

    broadband = [row for row in customers if row["internetService"] in {"Fiber_optic", "DSL"}
                 and all(row[field] is not None for field in ("contract", "tenure", "paymentMethod"))]
    weighted = Counter()
    covered = 0
    for group in groups_by_account(broadband, ()):
        counts = churn_by(group, lambda row: row["internetService"])
        if len(counts) < 2:
            continue
        covered += len(group)
        for service, outcomes in counts.items():
            weighted[service] += len(group) * outcomes["Yes"] / sum(outcomes.values())
    if covered:
        print(f"  Comparing {covered:,} accounts with the same contract and payment method")
        print("  and similar time as a customer, churn was "
              f"{weighted['Fiber_optic'] / covered:.1%} for fiber and "
              f"{weighted['DSL'] / covered:.1%} for DSL.")
    print("  The records identify service type. They cannot establish whether")
    print("  upgrading a customer's speed would make them more likely to stay.")


def main():
    customers = [row for row in load_customers(DATA) if row["churn"] in {"Yes", "No"}]
    show_best_fact(customers)
    show_internet(customers)


if __name__ == "__main__":
    main()
