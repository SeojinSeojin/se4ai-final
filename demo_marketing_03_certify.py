"""Compare shopping habits and campaign response in the marketing CSV."""

from math import comb, log, sqrt
from pathlib import Path
from statistics import quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = (
    ("MNTTOTAL", "Total product spending"),
    ("MNTWINES", "Wine spending"),
    ("NUMSTOREPURCHASES", "In-store purchases"),
    ("NUMWEBPURCHASES", "Online purchases"),
    ("NUMCATALOGPURCHASES", "Catalog purchases"),
    ("NUMDEALSPURCHASES", "Purchases on deal"),
)


def values(rows, column):
    return [row[column] for row in rows if row[column] != "?"]


def compare_shopping(rows, columns):
    teen = columns["TEENHOME"]
    families = [row for row in rows if row[teen] != "?" and row[teen] > 0]
    others = [row for row in rows if row[teen] == 0]

    print("Do households with teenagers shop differently?")
    print(f"Comparing {len(families):,} households with teens and "
          f"{len(others):,} without. Figures are averages per household.")
    # Conservative KS cutoff with a Bonferroni correction across shopping measures.
    ks_cutoff = sqrt(log(2 * len(SHOPPING) / 0.05) / 2)
    clear_differences = []
    for name, label in SHOPPING:
        with_teens = sorted(values(families, columns[name]))
        without_teens = sorted(values(others, columns[name]))
        if min(len(with_teens), len(without_teens)) < 2:
            print(f"  {label}. Too few observations to compare.")
            continue
        clear = (not ezr.cliffs(with_teens, without_teens)
                 and not ezr.ks(with_teens, without_teens, a=ks_cutoff))
        if clear:
            clear_differences.append(label.lower())
        print(f"  {label:<22} {ezr.adds(with_teens).mu:7.1f} vs "
              f"{ezr.adds(without_teens).mu:7.1f}"
              + ("  (clear difference)" if clear else ""))

    if clear_differences:
        print("Yes. The clearest differences are in "
              + ", ".join(clear_differences) + ".")
    else:
        print("The data show no clear, sizable differences on these measures.")


def response_test(high_yes, high_n, other_yes, other_n):
    """One-sided Fisher exact test for a higher response rate."""
    total_yes = high_yes + other_yes
    total_n = high_n + other_n
    return sum(comb(total_yes, count) * comb(total_n - total_yes, high_n - count)
               for count in range(high_yes, min(high_n, total_yes) + 1)
               ) / comb(total_n, high_n)


def compare_campaigns(rows, columns):
    print("\nDo big wine buyers respond to campaigns more often?")
    wine = columns["MNTWINES"]
    spending = values(rows, wine)
    if len(spending) < 2:
        print("Too few customers have a wine spending figure to compare.")
        return

    cutoff = quantiles(spending, n=4, method="inclusive")[2]
    big_buyers = [row for row in rows if row[wine] != "?" and row[wine] >= cutoff]
    others = [row for row in rows if row[wine] != "?" and row[wine] < cutoff]
    print(f"Big wine buyers are the top quarter by recorded wine spending "
          f"({cutoff:g} or more, including ties).")

    for name, label in (("RESPONSE", "Latest campaign"),
                        ("ACCEPTEDCMPOVERALL", "At least one earlier campaign")):
        big = values(big_buyers, columns[name])
        other = values(others, columns[name])
        if not big or not other:
            print(f"  {label}. Too few recorded responses to compare.")
            continue
        big_yes = sum(value > 0 for value in big)
        other_yes = sum(value > 0 for value in other)
        big_rate, other_rate = big_yes / len(big), other_yes / len(other)
        p_value = response_test(big_yes, len(big), other_yes, len(other))
        print(f"  {label}. {big_rate:.1%} ({big_yes:,}/{len(big):,}) vs "
              f"{other_rate:.1%} ({other_yes:,}/{len(other):,}).")
        if p_value < 0.025:  # 5% across the two campaign comparisons
            print(f"    Yes, by {(big_rate - other_rate) * 100:.1f} percentage points.")
        else:
            print("    The data do not establish a higher response rate.")
    print("These are observed response rates. They do not estimate the extra "
          "sales from mailing or calling these customers.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt.rstrip("+-"): col.at for col in table.cols.values()}
    compare_shopping(table.rows, columns)
    compare_campaigns(table.rows, columns)


if __name__ == "__main__":
    main()
