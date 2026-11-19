"""Answer two retention questions using observed customer churn."""

from collections import defaultdict
from pathlib import Path
from statistics import quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 50
MAX_CHURN = 0.05


def churn_rate(outcomes):
    return outcomes.has.get("Yes", 0) / outcomes.n


def describe(outcomes):
    if not outcomes.n:
        return "no recorded outcomes"
    return f"{churn_rate(outcomes):.1%} ({outcomes.has.get('Yes', 0):,} of {outcomes.n:,})"


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col.at for col in table.cols.values()}
    lines = columns["multipleLines"]
    churn = columns["churn"]
    monthly = columns["MonthlyCharges-"]
    contract = columns["contract"]
    internet = columns["internetService"]

    by_lines = defaultdict(ezr.Sym)
    for row in table.rows:
        if row[lines] != "?" and row[churn] in ("Yes", "No"):
            ezr.add(by_lines[row[lines]], row[churn])

    print("Are customers with more lines less likely to leave?")
    single, multiple = by_lines["No"], by_lines["Yes"]
    if single.n and multiple.n:
        difference = churn_rate(multiple) - churn_rate(single)
        if difference:
            direction = "higher" if difference > 0 else "lower"
            answer = "No" if difference > 0 else "Yes, in this customer history"
            print(f"{answer}. Customers with multiple lines had a "
                  f"{abs(difference) * 100:.1f} percentage point {direction} churn rate.")
        else:
            print("Both phone groups had the same observed churn rate.")
    else:
        print("There are too few recorded outcomes to compare the phone groups.")
    for key, label in (("No", "One phone line"), ("Yes", "Multiple phone lines"),
                       ("No_phone_service", "No phone service")):
        print(f"  {label} — {describe(by_lines[key])}")
    print("The data groups all customers with multiple lines together. "
          "These rates show an association and cannot establish the effect of adding a line.")

    print("\nWhich customers are lowest priority for retention promotions?")
    charges = [row[monthly] for row in table.rows if row[monthly] != "?"]
    cutoff = quantiles(charges, n=4, method="inclusive")[0]
    print(f"Start with customers paying ${cutoff:.2f} per month or less "
          "(the bottom quarter by monthly bill).")
    print(f"Look for groups with at least {MIN_GROUP_SIZE} known outcomes and "
          f"observed churn of {MAX_CHURN:.0%} or less.")

    by_plan = defaultdict(ezr.Sym)
    for row in table.rows:
        if (row[monthly] != "?" and row[monthly] <= cutoff
                and row[contract] != "?" and row[internet] != "?"
                and row[churn] in ("Yes", "No")):
            ezr.add(by_plan[row[contract], row[internet]], row[churn])

    qualifying = [
        (plan, outcomes) for plan, outcomes in by_plan.items()
        if outcomes.n >= MIN_GROUP_SIZE and churn_rate(outcomes) <= MAX_CHURN
    ]
    for (term, service), outcomes in sorted(qualifying, key=lambda item: churn_rate(item[1])):
        term_label = term.replace("_", "-").lower()
        service_label = "no internet service" if service == "No" else service.replace("_", " ")
        print(f"  {term_label.capitalize()} contract, {service_label} — {describe(outcomes)}")
    if not qualifying:
        print("No group met both criteria.")
    print(f"For comparison, overall churn was {describe(table.cols[churn])}.")


if __name__ == "__main__":
    main()
