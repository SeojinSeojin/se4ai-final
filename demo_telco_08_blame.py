"""Find a single churn signal and compare fiber with DSL."""

from collections import defaultdict
from itertools import chain

import ezr
from demo_telco_01_remember import DATA
from demo_telco_03_remember import describe
from demo_telco_07_blame import compare


def strongest_signal(header, rows, cols):
    names = header.copy()
    names[cols["customerID"]] = "customerIDX"
    names[cols["churn"]] = "Churn-"
    # Use the order of the recorded month counts when testing tenure splits.
    names[cols["tenure"]] = "Tenure"
    # Billing goals are customer facts for this churn-only analysis.
    for name in ("MonthlyCharges-", "TotalCharges-"):
        names[cols[name]] = name[:-1]

    churn = cols["churn"]
    labeled = [row[:churn] + [int(row[churn] == "Yes")] + row[churn + 1:]
               for row in rows]
    table = ezr.Tbl(chain([names], labeled))
    at, value, goes_left = ezr.cut(table, table.rows)

    print("Which single customer fact tells us the most about churn?")
    if (header[at], value) == ("contract", "Month_to_month"):
        print("  Contract type gave the clearest split.")
        labels = "Month-to-month contract", "One- or two-year contract"
    else:
        operator = "at or below" if isinstance(table.cols[at], ezr.Num) else "is"
        labels = f"{header[at]} {operator} {value}", "Other customers"
        print(f"  {header[at]} gave the clearest split.")
    groups = {True: [], False: []}
    for row in table.rows:
        groups[goes_left(row)].append(row[churn])
    for label, outcomes in zip(labels, groups.values()):
        describe(label, outcomes)
    print("  We compared two-group splits using one customer fact at a time.")


def internet_comparison(rows, cols):
    outcomes = defaultdict(list)
    matched = defaultdict(lambda: defaultdict(list))
    fields = ("internetService", "contract", "tenure", "paymentMethod", "churn")
    for row in rows:
        service, contract, tenure, payment, churn = (row[cols[name]] for name in fields)
        if service == "?":
            continue
        left = churn == "Yes"
        outcomes[service].append(left)
        if service in ("Fiber_optic", "DSL") and "?" not in (contract, tenure, payment):
            matched[contract, tenure // 12, payment][service].append(left)

    print("\nDoes faster internet service reduce churn?")
    for service, label in (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")):
        describe(label, outcomes[service])
    print("  We compared fiber and DSL customers with the same contract type,")
    print("  payment method, and 12-month tenure band.")
    compare("Fiber customers compared with DSL customers", matched, "Fiber_optic", "DSL")
    print("  These records give us no evidence that a fiber upgrade would reduce churn.")
    print("  They record service type rather than measured speed and cannot tell us")
    print("  what would happen if the same customer switched to fiber.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    cols = {name: at for at, name in enumerate(header)}
    rows = [row for row in source if row[cols["churn"]] in ("Yes", "No")]
    strongest_signal(header, rows, cols)
    internet_comparison(rows, cols)


if __name__ == "__main__":
    main()
