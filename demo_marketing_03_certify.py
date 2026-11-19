"""Compare shopping by teens at home and campaign response by wine spend."""

from math import comb
from pathlib import Path
from statistics import mean, quantiles

import ezr


def compare(rows, group, outcome):
    """Return known outcomes in the selected group and in everyone else."""
    selected, others = [], []
    for row in rows:
        if row[outcome] != "?" and (member := group(row)) is not None:
            (selected if member else others).append(row[outcome])
    return selected, others


def response_test(big_wine, others):
    """One-sided Fisher exact test for a higher response rate among big buyers."""
    observed = sum(big_wine)
    yes = observed + sum(others)
    total = len(big_wine) + len(others)
    size = len(big_wine)
    no = total - yes
    return sum(comb(yes, count) * comb(no, size - count)
               for count in range(observed, min(yes, size) + 1)) / comb(total, size)


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = {name: index for index, name in enumerate(source.names)}
    teen = columns["TEENHOME"]

    def has_teen(row):
        return None if row[teen] == "?" else row[teen] > 0

    print("Do households with teenagers shop differently?")
    clear_difference = False
    for name, label in (
        ("NUMSTOREPURCHASES+", "In store"),
        ("NUMWEBPURCHASES+", "Online"),
        ("NUMCATALOGPURCHASES+", "By catalog"),
        ("NUMDEALSPURCHASES+", "Using deals"),
    ):
        with_teens, without_teens = compare(source.rows, has_teen, columns[name])
        if min(len(with_teens), len(without_teens)) < 2:
            print(f"  {label} — too few records to compare.")
            continue
        different = not ezr.same(with_teens, without_teens)
        if different:
            clear_difference = True
        flag = "clear difference" if different else "no clear difference"
        print(f"  {label} — {mean(with_teens):.1f} vs {mean(without_teens):.1f} "
              f"purchases per customer ({flag}, "
              f"{len(with_teens):,} vs {len(without_teens):,} customers).")
    if clear_difference:
        print("Yes. The purchase histories show a different shopping pattern.")
    else:
        print("The recorded purchase counts show no clear difference.")
    print("Households with teens are shown first. The comparison checks both the")
    print("size of the gap and how the purchase counts are distributed.")

    print("\nDo big wine buyers respond more often?")
    wine = columns["MNTWINES"]
    spend = [row[wine] for row in source.rows if row[wine] != "?"]
    if len(spend) < 2:
        print("There are too few known wine purchases to set a spending cutoff.")
        return
    cutoff = quantiles(spend, n=4, method="inclusive")[2]

    def buys_big(row):
        return None if row[wine] == "?" else row[wine] >= cutoff

    big_wine, others = compare(source.rows, buys_big, columns["RESPONSE+"])
    print(f"Big wine buyers spent {cutoff:g} or more on wine (the top quarter, "
          "including ties at the cutoff).")
    if not big_wine or not others:
        print("There are too few known campaign responses to compare the groups.")
        return
    big_rate, other_rate = mean(big_wine), mean(others)
    gap = 100 * (big_rate - other_rate)
    print(f"  Big wine buyers — {big_rate:.1%} responded ({sum(big_wine):,} of {len(big_wine):,}).")
    print(f"  Other customers — {other_rate:.1%} responded ({sum(others):,} of {len(others):,}).")
    p = response_test(big_wine, others)
    if p < 0.05:
        print(f"Yes. Big wine buyers were {gap:.1f} percentage points more likely to respond.")
    else:
        print("The recorded campaign does not give clear evidence of a higher response rate.")
    print(f"  Statistical test for a higher rate (Fisher's exact test, p = {p:.2g}).")
    print("These comparisons use known values only and describe past behavior.")
    print("A randomized outreach test can measure how many extra responses paid contact generates.")


if __name__ == "__main__":
    main()
