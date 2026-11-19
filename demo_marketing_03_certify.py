"""Compare shopping habits and recorded campaign responses in the customer file."""

from math import log, sqrt
from pathlib import Path
from statistics import NormalDist, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Total spending",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "In-store purchases",
    "NUMDEALSPURCHASES+": "Purchases with a deal",
}


def values(rows, column):
    return [row[column] for row in rows if row[column] != "?"]


def compare_shopping(rows, columns):
    teen = columns["TEENHOME"]
    with_teens = [row for row in rows if row[teen] != "?" and row[teen] > 0]
    without_teens = [row for row in rows if row[teen] == 0]
    # Adjust the KS cutoff for the five comparisons. Use Cliff's delta
    # separately to screen out small differences in the rankings.
    cutoff = sqrt(log(2 * len(SHOPPING) / 0.05) / 2)
    clear = []
    details = []
    for name, label in SHOPPING.items():
        a = sorted(values(with_teens, columns[name]))
        b = sorted(values(without_teens, columns[name]))
        if min(len(a), len(b)) < 2:
            details.append(f"  {label}: too few records to compare.")
            continue
        mean_a, mean_b = ezr.mid(ezr.adds(a)), ezr.mid(ezr.adds(b))
        different = not ezr.ks(a, b, a=cutoff) and not ezr.cliffs(a, b)
        if different:
            clear.append(label.lower())
        details.append(
            f"  {label}: {mean_a:,.1f} vs {mean_b:,.1f}"
            f" ({len(a):,} vs {len(b):,} records)"
            + (" — clear difference" if different else "")
        )

    print("Do customers with teenagers at home shop differently?")
    if clear:
        print("Yes, the clearest differences were in " + ", ".join(clear) + ".")
    else:
        print("None of the measures showed a clear difference.")
    print(f"Average with teenagers ({len(with_teens):,} customers) vs "
          f"without teenagers ({len(without_teens):,} customers):")
    print(*details, sep="\n")
    print("A clear difference had to pass both a statistical check adjusted "
          "for five comparisons and a minimum difference in customer rankings.")


def compare_response(rows, columns):
    wine = columns["MNTWINES"]
    spending = values(rows, wine)
    print("\nDo big wine buyers respond to campaigns more often?")
    if len(spending) < 2:
        print("Too few customers have recorded wine spending to compare.")
        return

    cutoff = quantiles(spending, n=4, method="inclusive")[2]
    big = [row for row in rows if row[wine] != "?" and row[wine] >= cutoff]
    rest = [row for row in rows if row[wine] != "?" and row[wine] < cutoff]
    print(f"Big wine buyers spent at least {cutoff:,.2f} on wine "
          f"(the top quarter, including ties).")

    # Bonferroni-adjusted normal intervals for two differences in proportions.
    critical = NormalDist().inv_cdf(1 - 0.05 / 4)
    for label, name in [
        ("Latest campaign", "RESPONSE+"),
        ("At least one earlier campaign", "ACCEPTEDCMPOVERALL"),
    ]:
        a = [int(value > 0) for value in values(big, columns[name])]
        b = [int(value > 0) for value in values(rest, columns[name])]
        if not a or not b:
            print(f"  {label}: too few recorded responses to compare.")
            continue
        p, q = ezr.mid(ezr.adds(a)), ezr.mid(ezr.adds(b))
        margin = critical * sqrt(p * (1 - p) / len(a) + q * (1 - q) / len(b))
        gap = p - q
        low, high = gap - margin, gap + margin
        result = (
            "Yes, big wine buyers responded more often" if low > 0 else
            "Big wine buyers responded less often" if high < 0 else
            "The difference is unclear"
        )
        print(f"  {label}: {result}.")
        print(f"    {sum(a):,}/{len(a):,} ({p:.1%}) vs "
              f"{sum(b):,}/{len(b):,} ({q:.1%}). "
              f"The gap was {100 * gap:+.1f} percentage points "
              f"(adjusted interval {100 * low:+.1f} to {100 * high:+.1f}).")

    print("These are past response rates. The extra response a mailing or "
          "phone call would generate remains unknown.")


def main():
    """Read the MOOT table and report both comparisons."""
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {column.txt: column.at for column in table.cols.values()}
    compare_shopping(table.rows, columns)
    compare_response(table.rows, columns)


if __name__ == "__main__":
    main()
