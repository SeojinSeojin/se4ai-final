"""Compare long-tenure customers and examine paperless billing by demographic."""
from collections import Counter, defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def compare_long_tenure(rows, at, churn):
    tenure = at["tenure"]
    left = [row for row in rows if row[churn] == "Yes"
            and row[tenure] != "?" and 36 <= row[tenure] < 60]
    stayed = [row for row in rows if row[churn] == "No"
              and row[tenure] != "?" and row[tenure] >= 60]
    print("1. What separates customers who leave after several years?")
    print(f"Compared {len(left):,} customers who left after 3 to under 5 years "
          f"with {len(stayed):,} still with us after 5 or more years.")
    signals = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Electronic check payment", "paymentMethod", "Electronic_check"),
        ("Paperless billing", "paperlessBilling", "Yes"),
        ("Internet without tech support", "techSupport", "No"),
        ("Internet without online security", "onlineSecurity", "No"),
    ]
    differences = []
    for label, name, value in signals:
        left_col = ezr.adds((row[at[name]] for row in left), ezr.Sym())
        stayed_col = ezr.adds((row[at[name]] for row in stayed), ezr.Sym())
        left_share = left_col.has.get(value, 0) / left_col.n
        stayed_share = stayed_col.has.get(value, 0) / stayed_col.n
        differences.append((abs(left_share - stayed_share), label, left_share, stayed_share))
    for _, label, left_share, stayed_share in sorted(differences, reverse=True):
        print(f"  {label}: {left_share:.1%} of leavers vs {stayed_share:.1%} of stayers.")
    charges = at["MonthlyCharges-"]
    left_mean = ezr.mid(ezr.adds((row[charges] for row in left), ezr.Num()))
    stayed_mean = ezr.mid(ezr.adds((row[charges] for row in stayed), ezr.Num()))
    print(f"  Average monthly bill: ${left_mean:.2f} for leavers vs ${stayed_mean:.2f} for stayers.")
    print("These groups also differ in tenure, so the gaps can help you choose "
          "whom to contact, but they cannot tell you what made customers leave.")


def billing_comparison(rows, at, churn):
    print("\n2. Is paperless billing linked to churn in higher-risk demographics?")
    baseline = sum(row[churn] == "Yes" for row in rows) / len(rows)
    print(f"Overall, {baseline:.1%} of customers in the file left.")
    print("We grouped customers by senior status and whether they have a partner "
          "or dependents, and report groups with above-average churn.")
    groups = defaultdict(list)
    for row in rows:
        senior, partner, dependents = (row[at[name]] for name in
                                       ("SeniorCitizen", "partner", "dependents"))
        if "?" not in (senior, partner, dependents):
            groups[senior, partner == "Yes" or dependents == "Yes"].append(row)

    for (senior, family), group in sorted(groups.items(), reverse=True):
        group_rate = sum(row[churn] == "Yes" for row in group) / len(group)
        if group_rate <= baseline:
            continue
        age_label = "Seniors" if senior else "Non-seniors"
        family_label = "with a partner or dependents" if family else "with neither a partner nor dependents"
        print(f"  {age_label} {family_label}: {group_rate:.1%} left ({len(group):,} customers).")
        totals = Counter()
        leavers = Counter()
        strata = defaultdict(Counter)
        for row in group:
            billing = row[at["paperlessBilling"]]
            if billing not in ("Yes", "No"):
                continue
            left = row[churn] == "Yes"
            totals[billing] += 1
            leavers[billing] += left
            tenure, contract, internet = (row[at[name]] for name in
                                          ("tenure", "contract", "internetService"))
            if "?" not in (tenure, contract, internet):
                tenure_band = sum(tenure >= boundary for boundary in (12, 36, 60))
                strata[tenure_band, contract, internet][billing, left] += 1

        if not (totals["Yes"] and totals["No"]):
            print("    Too few billing options represented to compare churn.")
            continue
        print(f"    Paperless: {leavers['Yes'] / totals['Yes']:.1%} left (n={totals['Yes']:,}). "
              f"Paper bills: {leavers['No'] / totals['No']:.1%} left (n={totals['No']:,}).")
        weighted_rates = Counter()
        compared = 0
        for counts in strata.values():
            paperless = counts["Yes", True] + counts["Yes", False]
            paper = counts["No", True] + counts["No", False]
            if min(paperless, paper) < 5:
                continue
            # Give both billing options the same mix of customer profiles.
            weight = paperless + paper
            compared += weight
            weighted_rates["Yes"] += weight * counts["Yes", True] / paperless
            weighted_rates["No"] += weight * counts["No", True] / paper

        if compared:
            paperless_rate = weighted_rates["Yes"] / compared
            paper_rate = weighted_rates["No"] / compared
            print(f"    After accounting for contract, internet service, and tenure band: "
                  f"{paperless_rate:.1%} vs {paper_rate:.1%} "
                  f"({100 * (paperless_rate - paper_rate):+.1f} percentage points).")
            print(f"    This comparison covers {compared:,} customers in profiles "
                  "with at least five customers on each billing option.")
        else:
            print("    Too few customers with similar tenure, contracts, and internet service "
                  "to compare billing options.")

    print("Paperless billing can help flag customers for outreach where the gap persists. "
          "This snapshot cannot show whether changing how a bill is delivered would reduce churn.")


def main():
    records = ezr.csv(str(DATA))
    header = next(records)
    table = ezr.Tbl([header])
    for row in records:
        ezr.addRow(table, ["?" if cell == "" else cell for cell in row])
    at = {name: i for i, name in enumerate(table.names) if not name.endswith("X")}
    churn = at["churn"]
    rows = [row for row in table.rows if row[churn] in ("Yes", "No")]
    compare_long_tenure(rows, at, churn)
    billing_comparison(rows, at, churn)


if __name__ == "__main__":
    main()
