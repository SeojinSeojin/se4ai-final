"""Profile fiber churn and compare payment methods within similar customer groups."""

from bisect import bisect_right
from collections import defaultdict
from itertools import combinations
from math import erfc, sqrt
from statistics import median, quantiles

import ezr
from demo_telco_01_remember import DATA
from demo_telco_03_remember import churn_rate, describe


PAYMENT_LABELS = {
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
}


def fiber_profile(rows, cols):
    fiber = [row for row in rows if row[cols["internetService"]] == "Fiber_optic"]
    left, stayed = ([row for row in fiber if row[cols["churn"]] == outcome]
                    for outcome in ("Yes", "No"))
    print("What do fiber customers who left tend to have in common?")
    describe("Fiber customers", [row[cols["churn"]] == "Yes" for row in fiber])
    print(f"  {'Customer profile':32} {'Left':>12} {'Stayed':>12}")
    for label, name, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("No online security", "onlineSecurity", "No"),
        ("No tech support", "techSupport", "No"),
        ("Paid by electronic check", "paymentMethod", "Electronic_check"),
    ):
        summaries = [ezr.adds((row[cols[name]] for row in group), ezr.Sym())
                     for group in (left, stayed)]
        shares = [f"{s.has.get(value, 0) / s.n:.1%}" if s.n else "n/a"
                  for s in summaries]
        print(f"  {label:32} {shares[0]:>12} {shares[1]:>12}")
    for label, name, fmt in (("Median tenure (months)", "tenure", "{:g}"),
                             ("Median monthly bill", "MonthlyCharges-", "${:,.2f}")):
        values = [[row[cols[name]] for row in group if row[cols[name]] != "?"]
                  for group in (left, stayed)]
        a, b = (fmt.format(median(group)) if group else "n/a" for group in values)
        print(f"  {label:32} {a:>12} {b:>12}")
    print("  Fiber customers who left tended to be newer, on month-to-month")
    print("  contracts, and without online security or tech support.")


def payment_groups(rows, cols):
    payment, churn = (cols[name] for name in ("paymentMethod", "churn"))
    controls = [(name, at) for name, at in cols.items()
                if name not in {"customerID", "paymentMethod", "churn"} and not name.endswith("X")]
    known = [row for row in rows if row[payment] != "?"
             and all(row[at] != "?" for _, at in controls)]
    # Compare senior status exactly. Tenure is a month count.
    cuts = {at: quantiles([row[at] for row in known], n=4, method="inclusive")
            for name, at in controls if name in {"tenure", "MonthlyCharges-", "TotalCharges-"}}
    groups = defaultdict(lambda: defaultdict(list))
    for row in known:
        key = tuple(bisect_right(cuts[at], row[at]) if at in cuts else row[at]
                    for _, at in controls)
        groups[key][row[payment]].append(row[churn] == "Yes")
    return known, groups


def matched_gap(groups, first, second):
    """Return the overlap-weighted gap and its two-sided null test."""
    difference = weight = variance = matched = 0
    for group in groups.values():
        a, b = group.get(first), group.get(second)
        if not a or not b:
            continue
        n_a, n_b = len(a), len(b)
        n = n_a + n_b
        overlap = n_a * n_b / n
        difference += overlap * (churn_rate(a) - churn_rate(b))
        weight += overlap
        matched += n
        # Under equal churn rates, outcomes are exchangeable within this group.
        pooled = (sum(a) + sum(b)) / n
        variance += n_a * n_b * pooled * (1 - pooled) / (n - 1)
    if weight:
        p = erfc(abs(difference) / sqrt(2 * variance)) if variance else 1.0
        return difference / weight, matched, p


def compare_payments(rows, cols):
    known, groups = payment_groups(rows, cols)
    methods = {row[cols["paymentMethod"]] for row in known}
    pairs = list(combinations(sorted(methods, key=lambda method:
                                     (method != "Electronic_check", method)), 2))
    print("\nDoes payment method still matter among similar customers?")
    print(f"  Used {len(known):,} of {len(rows):,} customers with complete records.")
    print("  Compared customers with identical recorded categories and in the same")
    print("  quartile bands for tenure, monthly charges, and total charges. Each pair uses")
    print("  only groups with both methods and gives more weight to better overlap.")
    print("  A positive gap means higher churn for the first method. The statistical")
    print("  tests account for checking all six pairs (clear evidence at p < 0.05).")
    supported = []
    for first, second in pairs:
        comparison = matched_gap(groups, first, second)
        a, b = (PAYMENT_LABELS.get(method, method) for method in (first, second))
        if comparison is None:
            print(f"  {a} vs {b} — no comparable customers")
            continue
        gap, matched, p = comparison
        adjusted_p = min(1, p * len(pairs))
        print(f"  {a} vs {b} — {gap * 100:+.1f} percentage points "
              f"({matched:,} customers, adjusted p={adjusted_p:.3g})")
        if adjusted_p < 0.05:
            supported.append((first, gap))
    if supported and all(first == "Electronic_check" and gap > 0 for first, gap in supported):
        print("  Yes, payment method was associated with churn after matching.")
        print("  Electronic check was the only method with a clear excess in these comparisons.")
    elif supported:
        print("  Yes, churn differed between some payment methods after matching.")
    else:
        print("  The matched comparisons showed no clear payment-method difference.")
    print("  Each comparison applies to its matched customers. The observed gaps")
    print("  cannot establish whether switching payment methods would reduce churn.")


def main():
    source = ezr.csv(str(DATA))
    cols = {name: at for at, name in enumerate(next(source))}
    rows = [row for row in source if row[cols["churn"]] in ("Yes", "No")]
    fiber_profile(rows, cols)
    compare_payments(rows, cols)


if __name__ == "__main__":
    main()
