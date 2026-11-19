"""Compare single-fact churn predictors and observed churn by internet plan."""

from bisect import bisect_right
from collections import defaultdict
from math import log2
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def churn_summary(rows, churn_at):
    summary = ezr.Sym()
    for row in rows:
        ezr.add(summary, row[churn_at])
    return summary


def score_fact(column, training, testing, churn_at, baseline):
    """Measure held-out improvement in log loss from knowing one fact."""
    at = column.at
    cuts = []
    if isinstance(column, ezr.Num):
        values = sorted(row[at] for row in training if row[at] != "?")
        if values:
            cuts = sorted({values[len(values) * i // 10] for i in range(1, 10)})

    def group(row):
        value = row[at]
        return bisect_right(cuts, value) if cuts and value != "?" else value

    counts = defaultdict(ezr.Sym)
    for row in training:
        ezr.add(counts[group(row)], row[churn_at])

    gain = 0.0
    for row in testing:
        outcome = row[churn_at]
        prior = baseline.has[outcome] / baseline.n
        count = counts.get(group(row))
        # Shrink sparse groups toward the overall rate using two prior observations.
        predicted = ((count.has.get(outcome, 0) + 2 * prior) / (count.n + 2)
                     if count else prior)
        gain += log2(predicted / prior)
    return gain / len(testing)


def report_internet(rows, churn_at, internet_at, contract_at):
    plans = ("DSL", "Fiber_optic", "No")
    groups = defaultdict(ezr.Sym)
    totals = defaultdict(ezr.Sym)
    for row in rows:
        plan, contract = row[internet_at], row[contract_at]
        ezr.add(groups[contract, plan], row[churn_at])
        ezr.add(totals[plan], row[churn_at])

    def rate(summary):
        return summary.has.get("Yes", 0) / summary.n

    print("\nDoes faster internet reduce churn?")
    print("Fiber customers left more often than DSL customers in these records.")
    for plan, label in zip(plans, ("DSL", "Fiber optic", "No internet")):
        summary = totals[plan]
        print(f"  {label}: {rate(summary):.1%} left (of {summary.n:,} customers)")

    print("Churn by contract term among customers with DSL or fiber:")
    for contract in ("Month_to_month", "One_year", "Two_year"):
        dsl, fiber = (groups[contract, plan] for plan in plans[:2])
        print(f"  {contract.replace('_', ' ')}: DSL {rate(dsl):.1%} (n={dsl.n:,}), "
              f"fiber {rate(fiber):.1%} (n={fiber.n:,})")

    print("The file records service type rather than measured speed. Even within "
          "a contract term, fiber and DSL customers can differ in price, tenure "
          "or other ways. These comparisons cannot tell us what would happen "
          "to churn if we upgraded a customer.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    churn_at = table.names.index("churn")
    rows = [row for row in table.rows if row[churn_at] in ("Yes", "No")]
    shuffled = rows.copy()
    Random(42).shuffle(shuffled)
    split = len(shuffled) * 4 // 5
    training, testing = shuffled[:split], shuffled[split:]
    baseline = churn_summary(training, churn_at)
    # The charge columns are business goals in MOOT, but also observed facts
    # that can be compared against churn in this analysis.
    facts = [col for col in table.cols.values() if col.txt not in ("churn", "customerID")]
    best = max(facts, key=lambda col: score_fact(col, training, testing, churn_at, baseline))

    print(f"Which single fact best predicts churn? {best.txt.rstrip('+-').capitalize()}.")
    print(f"We compared {len(facts)} customer facts one at a time, using 80% of the "
          "records to estimate churn probabilities and the other 20% to check them.")
    by_value = defaultdict(ezr.Sym)
    for row in rows:
        ezr.add(by_value[row[best.at]], row[churn_at])
    for value, summary in sorted(by_value.items(), key=lambda item: -item[1].n)[:5]:
        label = str(value).replace("_", " ").capitalize()
        print(f"  {label}: {summary.has.get('Yes', 0) / summary.n:.1%} left "
              f"(of {summary.n:,} customers)")

    report_internet(rows, churn_at, table.names.index("internetService"),
                    table.names.index("contract"))


if __name__ == "__main__":
    main()
