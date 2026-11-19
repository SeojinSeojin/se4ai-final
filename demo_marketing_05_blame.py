"""Describe last-campaign nonresponders and frequent browsers who buy little."""

from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_marketing_01_remember import CHANNELS, FEATURES


def compare(groups, positions, fields, *, differences_only=False):
    for name, label in fields.items():
        first, second = [
            sorted(row[positions[name]] for row in group if row[positions[name]] != "?")
            for group in groups
        ]
        if not first or not second:
            continue
        if differences_only and (ezr.cliffs(first, second) or ezr.ks(first, second)):
            continue
        print(f"  {label} averaged {ezr.mid(ezr.adds(first)):.1f} vs "
              f"{ezr.mid(ezr.adds(second)):.1f}.")


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    positions = {name: at for at, name in enumerate(next(source))}
    rows = list(source)

    response = positions["RESPONSE+"]
    ignored, accepted = ([row for row in rows if row[response] == value] for value in (0, 1))
    print("What do customers who ignored the last campaign have in common?")
    print(f"  {len(ignored):,} of {len(ignored) + len(accepted):,} customers with a "
          f"recorded response did not accept. Comparing them with the {len(accepted):,} "
          "who accepted, these differences stood out.")
    compare((ignored, accepted), positions, {
        **FEATURES,
        "RECENCY": "Days since last purchase",
        "INCOME": "Income",
        "TEENHOME": "Teenagers at home",
    }, differences_only=True)
    print("  These are group averages. They describe tendencies across customers.")

    visits = positions["NUMWEBVISITSMONTH+"]
    visit_cutoff = quantiles([row[visits] for row in rows if row[visits] != "?"],
                             method="inclusive")[2]
    channels = [positions[name] for name in CHANNELS]
    frequent = [(row, sum(row[at] for at in channels)) for row in rows
                if row[visits] != "?" and row[visits] >= visit_cutoff
                and all(row[at] != "?" for at in channels)]
    purchase_cutoff = quantiles([total for _, total in frequent], method="inclusive")[0]
    low = [row for row, total in frequent if total <= purchase_cutoff]
    others = [row for row, total in frequent if total > purchase_cutoff]

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    print(f"  Frequent visitors had at least {visit_cutoff:g} website visits in a month "
          "(the top quarter, including ties).")
    print(f"  Of {len(frequent):,} frequent visitors with complete purchase counts, "
          f"{len(low):,} made {purchase_cutoff:g} or fewer recorded purchases across "
          "online, catalog and stores (the bottom quarter among frequent visitors, "
          "including ties).")
    low_total, other_total = (
        median(sum(row[at] for at in channels) for row in group) for group in (low, others)
    )
    print(f"  The typical customer in this group made {low_total:g} purchases, compared "
          f"with {other_total:g} for other frequent visitors, using medians.")
    print("  Here is how the low-purchase group compares with other frequent visitors.")
    compare((low, others), positions, {
        **{name: FEATURES[name] for name in CHANNELS},
        "INCOME": "Income",
        "KIDHOME": "Children at home",
    })
    print("  Purchases were low in stores and catalogs as well as online. Frequent "
          "visits alone are a weak signal of buying intent for this group.")
    print("  The data record monthly visits separately from purchase history. They "
          "cannot show what visitors came to do or where they stopped before buying.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
