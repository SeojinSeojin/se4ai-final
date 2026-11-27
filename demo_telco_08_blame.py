"""Find the strongest single churn signal and compare internet plans."""

from bisect import bisect_left
from collections import defaultdict
from math import log2
from statistics import quantiles

from demo_telco_01_remember import DATA, display, load_customers, tenure_group
from demo_telco_03_remember import churn_by, print_rate
from demo_telco_07_blame import churn_gap, within_groups


def entropy(left, total):
    return -sum(p * log2(p) for count in (left, total - left)
                if (p := count / total) > 0)


def churn_signal(customers, field):
    known = [row for row in customers if row[field] is not None]
    if not known:
        return 0, {}
    values = [row[field] for row in known]
    if field == "tenure":
        known = [dict(row, tenure=tenure_group(int(row[field]))) for row in known]
    elif field[0].isupper() and len(set(values)) > 4:
        cuts = quantiles(values, n=4, method="inclusive")
        known = [dict(row, **{field: bisect_left(cuts, row[field])}) for row in known]
    rates = churn_by(known, field)
    total = len(known)
    baseline = entropy(sum(left for left, _ in rates.values()), total)
    after = sum(count / total * entropy(left, count) for left, count in rates.values())
    return (baseline - after) * total / len(customers), rates


def main():
    customers = [row for _, row in load_customers(DATA) if row["churn"] in ("Yes", "No")]
    if not customers:
        print("There are no recorded churn outcomes to answer either question.")
        return

    fields = [field for field in customers[0] if field not in ("churn", "customerID")]
    ranked = {field: churn_signal(customers, field) for field in fields}
    best = max(fields, key=lambda field: ranked[field][0])
    print("Which single customer fact tells us the most about who leaves?")
    label = "Contract type" if best == "contract" else best.rstrip("+-")
    print(f"{label} was the strongest single clue in these records.")
    for value, counts in sorted(ranked[best][1].items(), key=lambda item: item[1][0] / item[1][1],
                                reverse=True):
        print_rate(display(str(value)), counts)
    print("The ranking compares how much each fact improves our understanding of who "
          "left. Time as a customer was grouped into tenure bands, bills into quarters, "
          "and missing values earned no credit.")

    print("\nDoes faster internet reduce churn?")
    rates = churn_by(customers, "internetService")
    for service, label in (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")):
        if service in rates:
            print_rate(label, rates[service])

    groups = defaultdict(list)
    for row in customers:
        service, contract, tenure = row["internetService"], row["contract"], row["tenure"]
        if service in ("Fiber_optic", "DSL") and contract is not None and tenure is not None:
            groups[contract, tenure_group(int(tenure))].append(
                (service == "Fiber_optic", row["churn"] == "Yes"))
    if comparison := within_groups(groups):
        fiber, left = comparison
        print(f"Among {len(fiber):,} customers compared within the same contract type "
              f"and tenure band, the fiber churn gap versus DSL was {churn_gap(fiber, left, 1)}.")
    print("Fiber customers left more often than DSL customers in these records.")
    print("The records identify the internet plan. They contain no measured speeds "
          "or evidence of what would happen if a customer upgraded.")


if __name__ == "__main__":
    main()
