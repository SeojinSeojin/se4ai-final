"""Profile fiber churn and compare payment methods within matched accounts."""

from collections import defaultdict
from itertools import chain
from math import erfc, sqrt

import ezr
from demo_telco_01_remember import DATA, label, observed_tenure, tenure_band
from demo_telco_03_remember import report
from demo_telco_04_remember_guess import churn_rate


ELECTRONIC = "Electronic_check"
BILL_BANDS = {"MonthlyCharges-": 10, "TotalCharges-": 200}


def fiber_profile(table, rows, column):
    churn = column("churn")
    fiber = [row for row in rows if row[column("internetService")] == "Fiber_optic"]
    report("Fiber customers who left", ezr.adds((row[churn] for row in fiber), ezr.Sym()))
    left, stayed = ([row for row in fiber if row[churn] == status] for status in ("Yes", "No"))
    print("  Among fiber customers who left versus fiber customers who stayed:")
    for field, value, description in (
        ("contract", "Month_to_month", "On month-to-month contracts"),
        ("techSupport", "No", "Without tech support"),
        ("onlineSecurity", "No", "Without online security"),
        ("paymentMethod", ELECTRONIC, "Paid by electronic check"),
    ):
        at = column(field)
        shares = []
        for group in (left, stayed):
            counts = ezr.adds((row[at] for row in group), ezr.Sym())
            shares.append(counts.has.get(value, 0) / counts.n)
        print(f"    {description} — {shares[0]:.1%} vs {shares[1]:.1%}")
    tenure = column("tenure")
    print(f"    Median time as a customer — {observed_tenure(left, tenure):g} vs "
          f"{observed_tenure(stayed, tenure):g} months")


def matched_groups(table, rows, column):
    excluded = {"customerID", "churn", "paymentMethod"}
    controls = [col for col in table.cols.values() if col.txt not in excluded]
    groups = defaultdict(lambda: defaultdict(ezr.Sym))
    for row in rows:
        if any(row[col.at] in ("?", "") for col in controls):
            continue
        method = row[column("paymentMethod")]
        if method in ("?", ""):
            continue
        key = tuple(
            tenure_band(row[col.at]) if col.txt == "tenure"
            else row[col.at] // BILL_BANDS[col.txt] if col.txt in BILL_BANDS
            else row[col.at]
            for col in controls
        )
        ezr.add(groups[key][method], row[column("churn")])
    return groups


def matched_comparison(pairs):
    """Return overlap-weighted rates and a stratified score-test p-value."""
    weighted_a = weighted_b = weight = variance = 0
    for a, b in pairs:
        total = a.n + b.n
        overlap = a.n * b.n / total
        weighted_a += overlap * churn_rate(a)
        weighted_b += overlap * churn_rate(b)
        weight += overlap
        pooled = (a.has.get("Yes", 0) + b.has.get("Yes", 0)) / total
        variance += overlap * pooled * (1 - pooled) * total / (total - 1)
    p = erfc(abs(weighted_a - weighted_b) / sqrt(2 * variance)) if variance else 1
    return weighted_a / weight, weighted_b / weight, p


def payment_answer(groups):
    methods = sorted({method for group in groups.values() for method in group} - {ELECTRONIC})
    print("  Across all service types, accounts were matched on every other recorded")
    print("  customer characteristic. Account IDs identify customers and were excluded.")
    print("  Tenure was grouped into 0–12, 13–24 and 25+ months, monthly charges")
    print("  into $10 bands and total charges into $200 bands. Incomplete records")
    print("  were excluded. The rates give both methods the same mix of customer")
    print("  profiles within each comparison, with more weight where both methods are common.")
    higher = []
    for method in methods:
        pairs = [(group[ELECTRONIC], group[method]) for group in groups.values()
                 if ELECTRONIC in group and method in group]
        if not pairs:
            print(f"  Electronic check vs {label(method)} — no matched accounts")
            continue
        electronic, other, p = matched_comparison(pairs)
        count = sum(a.n + b.n for a, b in pairs)
        print(f"  Electronic check vs {label(method)} — {electronic:.1%} vs {other:.1%} "
              f"({(electronic - other) * 100:+.1f} percentage points, {count:,} matched accounts)")
        if electronic > other and p * len(methods) < 0.05:
            higher.append(label(method))
    if higher:
        print("  Electronic check was linked to higher churn after matching, compared with "
              + ", ".join(higher) + ".")
    else:
        print("  The observed gaps could be due to chance. None met the 5% significance")
        print("  threshold after accounting for the three comparisons.")
    print("  Whether switching payment methods would reduce churn remains unknown.")


def main():
    source = ezr.csv(str(DATA))
    table = ezr.Tbl(chain([next(source)], (["?" if value == "" else value for value in row]
                                          for row in source)))
    column = table.names.index
    rows = [row for row in table.rows if row[column("churn")] in ("Yes", "No")]
    print("What do fiber customers who leave tend to have in common?")
    fiber_profile(table, rows, column)
    print("\nDoes payment method matter when comparing similar customers?")
    payment_answer(matched_groups(table, rows, column))


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
