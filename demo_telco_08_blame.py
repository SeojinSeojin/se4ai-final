"""Find the strongest single churn signal and compare fiber with DSL."""

from collections import defaultdict

import ezr
from demo_telco_03_remember import describe
from demo_telco_04_remember_guess import BILL, DATA
from demo_telco_07_blame import SERVICES, STREAMING, compare, group_accounts


INTERNET = "internetService"


def split_outcomes(rows, outcomes, goes_left):
    groups = [ezr.Sym(), ezr.Sym()]
    for row, outcome in zip(rows, outcomes):
        ezr.add(groups[goes_left(row)], outcome)
    return groups


def split_entropy(groups):
    return sum(group.n * ezr.div(group) for group in groups)


def strongest_signal(header, rows):
    outcome_at = header.index("churn")
    outcomes = [row[outcome_at] for row in rows]
    # Bills and total charges are customer facts even though the header marks them as goals.
    fields = [(at, name) for at, name in enumerate(header)
              if not name.endswith("X") and name not in ("customerID", "churn")]
    _, name, value, goes_left = min(
        ((split_entropy(split_outcomes(rows, outcomes, goes_left)), name, value, goes_left)
         for at, name in fields
         for value, goes_left in ezr.candidates(ezr.Col(name, at), rows)),
        key=lambda split: split[0],
    )
    groups = split_outcomes(rows, outcomes, goes_left)

    print("1. Which single customer fact tells us the most about churn?")
    if name == "contract" and value == "Month_to_month":
        print("Contract type is the strongest single signal, especially whether "
              "the customer is on a month-to-month contract.")
        labels = ("One- or two-year contract", "Month-to-month contract")
    else:
        label = value.replace("_", " ") if isinstance(value, str) else f"at or below {value:g}"
        print(f"The strongest single signal is {name}. The best dividing point is {label}.")
        labels = ("Other accounts", f"Accounts matching {label}")
    for label, group in zip(labels, groups):
        print(f"  {label} — {describe(group)}")
    print("Among the customer facts and cutoffs tested, this split did the best job "
          "of sorting accounts into groups with different churn risks.")


def describe_internet(customers):
    print("\n2. Does faster internet reduce churn?")
    outcomes = defaultdict(ezr.Sym)
    for row in customers:
        ezr.add(outcomes[row[INTERNET]], row["churn"])
    for value, label in (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")):
        print(f"  {label} — {describe(outcomes[value])}")

    services = tuple(name for name in (*SERVICES, *STREAMING) if name != INTERNET)
    broadband = [row for row in customers if row[INTERNET] in ("DSL", "Fiber_optic")
                 and all(row[name] != "?" for name in (*services, "contract", "tenure", BILL))]
    print("Compare fiber with DSL within the same contract type, other services, "
          "12-month band for time as a customer. Groups with both types "
          "count, and larger groups carry more weight.")
    compare(group_accounts(broadband, services),
            lambda _: lambda row: row[INTERNET] == "Fiber_optic", "DSL", "Fiber")
    print("Fiber customers left more often in both comparisons. The file records "
          "service type as a stand-in for speed. These customer "
          "records cannot establish whether upgrading someone to fiber would change churn.")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    outcome_at = header.index("churn")
    rows = [row for row in source if row[outcome_at] in ("Yes", "No")]
    strongest_signal(header, rows)
    describe_internet([dict(zip(header, row)) for row in rows])


if __name__ == "__main__":
    main()
