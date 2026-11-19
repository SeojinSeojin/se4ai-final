"""Check two marketing claims against the customer records."""

from math import comb
from statistics import quantiles

import ezr
from demo_marketing_01_remember import CHANNELS, DATA


SHOPPING = (
    ("Overall spend", "MNTTOTAL"),
    ("Online purchases", CHANNELS[0]),
    ("Catalog purchases", CHANNELS[1]),
    ("In-store purchases", CHANNELS[2]),
)


def known_values(rows, at):
    return [row[at] for row in rows if row[at] != "?"]


def compare_families(rows, columns):
    teen = columns["TEENHOME"]
    families = [row for row in rows if row[teen] != "?" and row[teen] > 0]
    others = [row for row in rows if row[teen] == 0]
    print("Do households with teenagers shop differently?")
    print(f"  Comparing {len(families):,} households with teens and "
          f"{len(others):,} without teens.")
    print("  Measure                 With teens   Without teens   Clear difference?")
    differences = []
    for label, name in SHOPPING:
        with_teens = known_values(families, columns[name])
        without_teens = known_values(others, columns[name])
        a, b = ezr.adds(with_teens).mu, ezr.adds(without_teens).mu
        clear = not ezr.same(with_teens, without_teens)
        if clear:
            differences.append(f"{'higher' if a > b else 'lower'} {label.lower()}")
        print(f"  {label:23} {a:10.1f} {b:15.1f}   {'Yes' if clear else 'No'}")

    if differences:
        print(f"  Yes. Households with teens had {', '.join(differences)} on average.")
    else:
        print("  No clear differences on the shopping measures checked.")
    print("  The check compares the full spread of spending and purchase counts,")
    print("  including how often customers fall at the low and high ends.")


def compare_wine_buyers(rows, columns):
    wine, response = columns["MNTWINES"], columns["RESPONSE+"]
    cutoff = quantiles(known_values(rows, wine), n=4, method="inclusive")[-1]
    big = [row[response] for row in rows if row[wine] != "?" and row[wine] >= cutoff
           and row[response] in (0, 1)]
    rest = [row[response] for row in rows if row[wine] != "?" and row[wine] < cutoff
            and row[response] in (0, 1)]
    big_yes, rest_yes = sum(big), sum(rest)
    big_rate, rest_rate = big_yes / len(big), rest_yes / len(rest)

    # Fisher's exact test, one-sided because the claim is a higher response rate.
    total_yes = big_yes + rest_yes
    total_no = len(big) + len(rest) - total_yes
    p = sum(comb(total_yes, yes) * comb(total_no, len(big) - yes)
            for yes in range(big_yes, min(len(big), total_yes) + 1)
            ) / comb(len(big) + len(rest), len(big))

    print("\nDo big wine buyers respond more often?")
    print(f"  Big wine buyers are the top quarter by wine spend (at least {cutoff:g}).")
    print(f"  Last campaign: {big_yes}/{len(big)} ({big_rate:.1%}) among big wine buyers,")
    print(f"  versus {rest_yes}/{len(rest)} ({rest_rate:.1%}) among other buyers.")
    print(f"  The response rate gap was {100 * (big_rate - rest_rate):+.1f} percentage points.")
    if p < 0.05:
        print("  Yes. Big wine buyers were more likely to respond to the recorded campaign.")
    else:
        print("  The recorded campaign gives no clear evidence of a higher response rate.")
    print(f"  Statistical check for a higher rate: p = {p:.3g}.")
    print("  These records show past behavior. A new offer may get a different response.")


def main():
    source = ezr.csv(str(DATA))
    columns = {name: at for at, name in enumerate(next(source))}
    rows = list(source)
    compare_families(rows, columns)
    compare_wine_buyers(rows, columns)


if __name__ == "__main__":
    main()
