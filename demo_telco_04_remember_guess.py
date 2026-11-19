"""Find high-bill retention candidates and estimate churn for an example signup."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles

import ezr
from demo_marketing_02_guess import fit, predict
from demo_telco_01_remember import FIELDS, label
from demo_telco_03_remember import print_rates


def retention_candidates(rows, columns):
    monthly, contract, churn, customer_id = (
        columns[name] for name in ("MonthlyCharges-", "contract", "churn", "customerID")
    )
    billed = [row for row in rows if row[monthly] != "?"]
    cutoff = quantiles([row[monthly] for row in billed], n=4, method="inclusive")[2]
    high_bills = [row for row in billed if row[monthly] >= cutoff and row[contract] != "?"]
    by_contract = defaultdict(Counter)
    for row in high_bills:
        by_contract[row[contract]][row[churn]] += 1
    ranked = sorted(by_contract, key=lambda term:
                    by_contract[term]["Yes"] / sum(by_contract[term].values()), reverse=True)

    print("Which high-paying customers are most at risk of leaving?")
    print(f"High-paying means a monthly bill of ${cutoff:,.2f} or more "
          "(the top-quarter cutoff).")
    print_rates((f"{label(term).capitalize()} contract", by_contract[term]) for term in ranked)
    highest_risk = ranked[0]
    candidates = sorted(
        (row for row in high_bills if row[contract] == highest_risk and row[churn] == "No"),
        key=lambda row: row[monthly], reverse=True,
    )
    print(f"For limited outreach, start with the highest bills in the "
          f"{label(highest_risk).lower()} group. These customers were recorded as staying.")
    for row in candidates[:5]:
        print(f"- {row[customer_id]} pays ${row[monthly]:,.2f} per month.")


def example_guess(names, rows, columns):
    churn = columns["churn"]
    target = "Churn+"
    model_names = ["MonthlyCharges" if name == "MonthlyCharges-" else
                   target if name == "churn" else name for name in names]
    example, *training = rows
    # Encode churn numerically so the shared predictor returns a proportion.
    training = [row[:churn] + [int(row[churn] == "Yes")] + row[churn + 1:]
                for row in training]
    model = fit(ezr.Tbl([model_names]), training, FIELDS.keys() | {"MonthlyCharges"}, {target})
    rate = predict(model, example)[target]

    print("\nHow likely is a new customer to leave in the next year?")
    print("No new customer profile was supplied, so this example uses the first "
          "customer in the file and leaves them out of the comparison group.")
    print(f"Example {example[columns['customerID']]} has a "
          f"{label(example[columns['contract']]).lower()} contract and pays "
          f"${example[columns['MonthlyCharges-']]:,.2f} per month.")
    print(f"Of the {min(30, len(training))} customers with the most similar plans, "
          f"services, and billing, {rate:.1%} were recorded as leaving.")
    print("The file gives no churn observation window, so it cannot tell us "
          "the chance of leaving within 12 months.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    columns = {name: index for index, name in enumerate(names)}
    rows = [row for row in source if row[columns["churn"]] in ("Yes", "No")]
    retention_candidates(rows, columns)
    example_guess(names, rows, columns)


if __name__ == "__main__":
    main()
