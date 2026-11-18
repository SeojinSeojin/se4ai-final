"""Compare shopping habits and campaign response for Sam."""

from math import log, sqrt
from pathlib import Path
from statistics import mean

import ezr
from demo_marketing_02_guess import CHANNELS


SHOPPING = {
    **CHANNELS,
    "Purchases using a deal (may overlap channels)": "NUMDEALSPURCHASES+",
    "Total recorded spending": "MNTTOTAL",
}
CAMPAIGNS = {
    "Responded to the last campaign": "RESPONSE+",
    "Accepted at least one of five earlier campaigns": "ACCEPTEDCMPOVERALL",
}
# Bonferroni adjustment of the two-sample KS critical value across all comparisons.
CRITICAL = sqrt(log(2 * (len(SHOPPING) + len(CAMPAIGNS)) / 0.05) / 2)


def compare(rows, columns, group, cutoff, measures, rates=False):
    group_at = columns[group]
    results = []
    for label, name in measures.items():
        value_at = columns[name]
        above, below = [], []
        for row in rows:
            key, value = row[group_at], row[value_at]
            if key != "?" and value != "?":
                (above if key >= cutoff else below).append(value > 0 if rates else value)
        if not above or not below:
            print(f"  {label} — insufficient records for a comparison.")
            continue
        clear = not ezr.ks(sorted(above), sorted(below), a=CRITICAL)
        averages = mean(above), mean(below)
        results.append((clear, *averages))
        fmt = ".1%" if rates else ",.2f"
        evidence = "clear difference" if clear else "no clear difference"
        print(f"  {label} — {averages[0]:{fmt}} (n={len(above):,}) vs "
              f"{averages[1]:{fmt}} (n={len(below):,}), {evidence}.")
    return results


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))
               if not name.endswith("X")}
    rows = list(source)

    print("Do families with teenagers really shop differently?")
    print("Average per customer, with at least one teen at home vs no teens at home.")
    shopping = compare(rows, columns, "TEENHOME", 1, SHOPPING)
    if any(clear for clear, *_ in shopping):
        print("Yes, the shopping patterns differ in these records. "
              "The figures show how often each group buys and how much it spends.")
    else:
        print("These records give no clear evidence of different shopping patterns.")

    print("\nDo our big wine buyers really respond to campaigns more than everyone else?")
    wine = sorted(row[columns["MNTWINES"]] for row in rows
                  if row[columns["MNTWINES"]] != "?")
    if wine:
        cutoff = wine[len(wine) * 3 // 4]
        print(f"Big wine buyers spent {cutoff:,} or more on wine, roughly the top quarter "
              "including ties. Rates show big buyers vs all other customers with wine spending recorded.")
        campaigns = compare(rows, columns, "MNTWINES", cutoff, CAMPAIGNS, rates=True)
        if campaigns and all(clear and high > low for clear, high, low in campaigns):
            print("Yes, big wine buyers responded more often on both campaign measures.")
        else:
            print("The rates above show how the evidence varies by campaign measure.")
    else:
        print("There are no recorded wine spending values to define big wine buyers.")

    print("\nEach comparison uses customers with both values recorded. "
          "The distribution tests account for the seven comparisons at a 5% overall threshold.")
    print("These are patterns in past records. They do not establish what caused the differences.")


if __name__ == "__main__":
    main()
