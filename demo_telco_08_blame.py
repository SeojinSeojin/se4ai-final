"""Find the strongest single churn signal and compare fiber with DSL."""

from bisect import bisect_right
from collections import defaultdict
from math import log
from random import Random
from statistics import mean, quantiles

import ezr
from demo_telco_01_remember import DATA, GROUPS
from demo_telco_03_remember import report
from demo_telco_07_blame import BILL, compare


MISSING = ("", "?")


def single_fact_loss(field, train, test, baseline):
    cutoffs = []
    if isinstance(ezr.Col(field), ezr.Num):
        values = [row[field] for row in train if row[field] not in MISSING]
        if len(values) > 1:
            cutoffs = quantiles(values, n=10, method="inclusive")

    def group(row):
        value = row[field]
        if value in MISSING:
            return "?"
        return bisect_right(cutoffs, value) if cutoffs else value

    rates = defaultdict(ezr.Num)
    for row in train:
        if group(row) != "?":
            ezr.add(rates[group(row)], row["churn"] == "Yes")

    losses = []
    for row in test:
        summary = rates.get(group(row))
        chance = baseline
        if summary:
            # Shrink estimates for rare values toward the overall churn rate.
            chance = (ezr.mid(summary) * summary.n + 10 * baseline) / (summary.n + 10)
        losses.append(-log(chance if row["churn"] == "Yes" else 1 - chance))
    return mean(losses)


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    churn = header.index("churn")
    customers = [dict(zip(header, row)) for row in source if row[churn] in ("Yes", "No")]

    shuffled = customers.copy()
    Random(42).shuffle(shuffled)
    split = len(shuffled) * 4 // 5
    train, test = shuffled[:split], shuffled[split:]
    baseline = ezr.mid(ezr.adds(row["churn"] == "Yes" for row in train))
    fields = [field for field in header
              if not field.endswith("X") and field not in ("customerID", "churn")]
    strongest = min(fields, key=lambda field: single_fact_loss(field, train, test, baseline))

    print("Which single customer fact tells us the most about churn?")
    label = GROUPS.get(strongest, strongest.rstrip("+-"))
    print(f"  {label} gave the most accurate churn probabilities on "
          f"{len(test):,} customers held back for testing.")
    print("  Each estimate used one customer detail at a time, with numeric "
          "columns grouped into bands.")
    if strongest == "contract":
        for value, label in (("Month_to_month", "Month to month"),
                             ("One_year", "One year"), ("Two_year", "Two years")):
            report(label, ezr.adds(row["churn"] == "Yes" for row in customers
                                   if row["contract"] == value))

    print("\nDoes faster internet reduce churn?")
    service_rates = {}
    for value, label in (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")):
        summary = ezr.adds(row["churn"] == "Yes" for row in customers
                           if row["internetService"] == value)
        service_rates[value] = ezr.mid(summary)
        report(label, summary)

    broadband = [row for row in customers if row["internetService"] in ("Fiber_optic", "DSL")
                 and all(row[field] not in MISSING for field in ("contract", "tenure", BILL))]
    print("  Comparing fiber and DSL within the same contract type and year of tenure, "
          "with both services given equal weight within each group")
    compare(broadband, ("contract",),
            lambda group: lambda row: row["internetService"] == "Fiber_optic",
            ("Fiber", "DSL"))

    direction = {True: "higher", False: "lower"}
    fiber, dsl = service_rates["Fiber_optic"], service_rates["DSL"]
    if fiber != dsl:
        print(f"  Overall, fiber customers had {direction[fiber > dsl]} churn than DSL customers.")
    print("  The data records service type as a proxy for speed. "
          "Whether upgrading a customer to a faster plan would change churn remains unknown.")


if __name__ == "__main__":
    main()
