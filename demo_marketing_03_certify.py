"""Compare shopping habits and recorded campaign response across customer groups."""

from statistics import mean

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import CHANNEL_LABELS, RESPONSE


def compare(rows, group_at, value_at, cutoff):
    """Return measured values for customers below and at or above a cutoff."""
    below, above = [], []
    for row in rows:
        group, value = row[group_at], row[value_at]
        if group != "?" and value != "?":
            (above if group >= cutoff else below).append(value)
    return below, above


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    column = source.names.index
    teen = column("TEENHOME")

    print("Do households with teenagers shop differently?")
    differences = 0
    measures = (*zip(CHANNELS, CHANNEL_LABELS),
                ("NUMDEALSPURCHASES+", "Purchases on a deal"),
                ("MNTTOTAL", "Total spend"))
    for name, label in measures:
        without, with_teens = compare(source.rows, teen, column(name), 1)
        different = not ezr.same(without, with_teens)
        if different:
            differences += 1
        print(f"  {label}: {mean(with_teens):.1f} with teens (n={len(with_teens):,}), "
              f"{mean(without):.1f} without (n={len(without):,}), per customer on average. "
              f"{'Clear difference' if different else 'No clear difference'}.")
    if differences:
        print(f"  Yes. The groups differed on {differences} of the {len(measures)} measures shown.")
    else:
        print("  We found no clear differences on the measures shown.")

    print("\nDo big wine buyers respond to campaigns more often?")
    wine = column("MNTWINES")
    spend = sorted(row[wine] for row in source.rows if row[wine] != "?")
    cutoff = spend[3 * len(spend) // 4]
    others, big_buyers = compare(source.rows, wine, column(RESPONSE), cutoff)
    other_rate, big_rate = mean(others), mean(big_buyers)
    print(f"  Big wine buyers spent {cutoff:,} or more on wine (roughly the top quarter).")
    print(f"  {big_rate:.1%} said yes to the recorded campaign "
          f"({sum(big_buyers):,} of {len(big_buyers):,}), compared with "
          f"{other_rate:.1%} of other buyers ({sum(others):,} of {len(others):,}).")
    if ezr.same(others, big_buyers):
        print("  The records show no clear difference in response rates.")
    else:
        direction = "more" if big_rate > other_rate else "less"
        print(f"  Big wine buyers responded {direction} often, by "
              f"{abs(big_rate - other_rate) * 100:.1f} percentage points.")
    print("  These are past results. They cannot tell us how many extra sales a new mailing or call would generate.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
