"""Summarize historical churn for a limited retention budget."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def churn_summary(outcomes):
    counts = ezr.adds(outcomes, ezr.Sym("churn"))
    left = counts.has.get("Yes", 0)
    return f"{left / counts.n:.1%} left ({left:,} of {counts.n:,})"


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    columns = [header.index(name) for name in
               ("multipleLines", "MonthlyCharges-", "contract", "churn")]
    rows = [tuple(row[index] for index in columns) for row in source]
    known_churn = [row for row in rows if row[-1] in {"Yes", "No"}]

    print("Are customers with more lines less likely to switch?")
    print("No. In this dataset, customers with multiple phone lines left more often.")
    for value, label in (("Yes", "Multiple phone lines"), ("No", "One phone line"),
                         ("No_phone_service", "No phone service")):
        print(f"  {label}: {churn_summary(churn for lines, _, _, churn in known_churn if lines == value)}")
    print("These figures describe past customer behavior and do not establish what caused it.")

    charges = sorted(charge for _, charge, _, _ in rows
                     if isinstance(charge, (int, float)))
    cutoff = charges[(len(charges) - 1) // 4]
    low_charge = [(contract, churn) for _, charge, contract, churn in known_churn
                  if isinstance(charge, (int, float)) and charge <= cutoff]
    print("\nWho should be lowest priority for retention promotions?")
    print(f"Customers on two-year contracts paying ${cutoff:.2f} per month or less.")
    print("That price is the 25th-percentile cutoff, with ties included.")
    print("Among customers paying that much or less:")
    for value, label in (("Two_year", "Two-year contract"), ("One_year", "One-year contract"),
                         ("Month_to_month", "Month-to-month contract")):
        print(f"  {label}: {churn_summary(churn for contract, churn in low_charge if contract == value)}")


if __name__ == "__main__":
    main()
