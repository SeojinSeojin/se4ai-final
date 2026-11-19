"""Compare long-tenure accounts and examine paperless billing by demographic."""

from collections import defaultdict
from itertools import chain

import ezr
from demo_telco_01_remember import DATA, observed_tenure, tenure_band
from demo_telco_03_remember import report
from demo_telco_04_remember_guess import churn_rate
from demo_telco_05_blame import ELECTRONIC, matched_comparison


def long_tenure_answer(rows, column):
    tenure, churn = column("tenure"), column("churn")
    left, same_tenure, longer = [], [], []
    for row in rows:
        months = row[tenure]
        if months == "?":
            continue
        if 36 <= months < 60:
            (left if row[churn] == "Yes" else same_tenure).append(row)
        elif months >= 60 and row[churn] == "No":
            longer.append(row)

    print("What separates customers who left after several years from longer-staying customers?")
    for title, group in (
        ("Left at 36–59 months", left),
        ("Still with us at 60+ months", longer),
        ("Still with us at 36–59 months", same_tenure),
    ):
        print(f"  {title} — {len(group):,} customers, median "
              f"{observed_tenure(group, tenure):g} months")
    print("  Shares below follow that same order.")
    for field, value, title in (
        ("contract", "Month_to_month", "On month-to-month contracts"),
        ("contract", "Two_year", "On two-year contracts"),
        ("internetService", "Fiber_optic", "Using fiber internet"),
        ("techSupport", "No", "With internet service but no tech support"),
        ("paymentMethod", ELECTRONIC, "Paying by electronic check"),
    ):
        at = column(field)
        counts = [ezr.adds((row[at] for row in group), ezr.Sym())
                  for group in (left, longer, same_tenure)]
        shares = [f"{count.has.get(value, 0) / count.n:.1%}" for count in counts]
        print(f"  {title} — {' vs '.join(shares)}")
    print("  Contract type stands out. Month-to-month contracts were much more common")
    print("  among customers who left, even compared with those at similar tenure.")
    print("  The snapshot records tenure at departure or at the time of observation.")


def billing_answer(rows, column):
    billing, churn, tenure = map(column, ("paperlessBilling", "churn", "tenure"))
    senior, partner, dependents = map(column, ("SeniorCitizen", "partner", "dependents"))
    controls = [column(field) for field in (
        "SeniorCitizen", "partner", "dependents", "gender", "contract",
        "internetService", "paymentMethod",
    )]
    overall = ezr.adds((row[churn] for row in rows), ezr.Sym())
    print("\nDoes paperless billing increase churn risk in higher-risk demographics?")
    print(f"  Overall, {churn_rate(overall):.1%} of customers left. The two groups below")
    print("  had above-average churn and can overlap.")
    print("  The adjusted comparison uses accounts with the same demographics, contract,")
    print("  internet service, payment method and tenure band (0–12, 13–24 or 25+ months).")
    print("  It gives more weight to profiles where both billing options are common.")

    for title, group in (
        ("Senior citizens", [row for row in rows if row[senior] == 1]),
        ("Customers with neither a partner nor dependents",
         [row for row in rows if row[partner] == row[dependents] == "No"]),
    ):
        outcomes = defaultdict(ezr.Sym)
        profiles = defaultdict(lambda: defaultdict(ezr.Sym))
        for row in group:
            option = row[billing]
            if option not in ("Yes", "No"):
                continue
            ezr.add(outcomes[option], row[churn])
            values = tuple(row[at] for at in controls)
            if "?" not in values and row[tenure] != "?":
                key = (*values, tenure_band(row[tenure]))
                ezr.add(profiles[key][option], row[churn])
        report(title, ezr.adds((row[churn] for row in group), ezr.Sym()))
        report("  Paperless billing", outcomes["Yes"])
        report("  Paper billing", outcomes["No"])
        pairs = [(profile["Yes"], profile["No"]) for profile in profiles.values()
                 if "Yes" in profile and "No" in profile]
        if pairs:
            paperless, paper, p = matched_comparison(pairs)
            count = sum(a.n + b.n for a, b in pairs)
            print(f"    Adjusted churn — {paperless:.1%} paperless vs {paper:.1%} paper "
                  f"({100 * (paperless - paper):+.1f} percentage points, {count:,} accounts)")
            if p >= 0.025:  # 5% overall threshold across the two comparisons
                print("    After adjustment, the gap could be due to chance.")
        else:
            print("    No comparable accounts had both billing options represented.")
    print("  These records cannot tell us whether switching billing options changes churn.")


def main():
    source = ezr.csv(str(DATA))
    table = ezr.Tbl(chain([next(source)], (["?" if value == "" else value for value in row]
                                          for row in source)))
    column = table.names.index
    churn = column("churn")
    rows = [row for row in table.rows if row[churn] in ("Yes", "No")]
    long_tenure_answer(rows, column)
    billing_answer(rows, column)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
