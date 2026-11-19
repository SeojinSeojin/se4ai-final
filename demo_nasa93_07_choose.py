"""Choose NASA project precedents with a limited review of historical outcomes."""

from pathlib import Path
from random import seed
from statistics import median

import ezr
from demo_nasa93_04_flow import TARGETS
from demo_nasa93_05_blame import FACTORS, RATINGS


LOOKUP_BUDGET = 20
SETUP = ("team", "pmat", "resl", "acap", "pcap", "pcon", "tool", "sced")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    records = ezr.csv(str(path))
    names = next(records)
    at = {name: index for index, name in enumerate(names)}
    size, effort, defects = (at[name] for name in ("Kloc+", *TARGETS))
    history = list(records)
    candidates = []
    originals = {}
    for row in history:
        if "?" in (row[size], row[effort], row[defects]) or row[size] <= 0:
            continue
        candidate = row.copy()
        candidate[effort] = candidate[defects] = "?"
        candidates.append(candidate)
        originals[id(candidate)] = row

    def lookup(candidate):
        return originals[id(candidate)]

    def show(row):
        settings = ", ".join(
            f"{FACTORS[name]} {RATINGS.get(row[at[name]], 'unknown')}"
            for name in SETUP
        )
        print(f"Project {row[at['idX']]} used this setup — {settings}.")
        print(f"It delivered {row[size]:g} thousand lines with "
              f"{row[effort]:,.1f} staff-months and {row[defects]:,.0f} recorded defects.")

    print("Which team and process setup gave the best overall results?")
    if len(candidates) < ezr.the.Start:
        print("Too few projects have complete outcomes for either decision.")
        return
    seed(42)
    pool = ezr.Tbl([names, *candidates])
    reviewed = ezr.acquire(pool, cap=LOOKUP_BUDGET, label=lookup)
    reviewed_table = ezr.clone(pool, reviewed)
    winner = min(reviewed, key=lambda row: ezr.ydist(reviewed_table, row))
    print(f"We opened {len(reviewed)} of {len(history)} project files in this replay "
          f"({len(reviewed) / len(history):.0%}). We started with {ezr.the.Start} at "
          "random, then favored setups similar to the better results so far.")
    print("The strongest balance among those reviewed gives equal weight to more "
          "delivered code, fewer staff-months and fewer defects.")
    show(winner)

    print("\nWhich setup should Morgan use for a high-reliability flight project?")
    peers = [row for row in reviewed if row[at["rely"]] in ("h", "vh", "xh")]
    if not peers:
        print("The review found no projects with high or higher required reliability.")
        return
    budget = median(row[effort] / row[size] for row in peers)
    affordable = [row for row in peers if row[effort] / row[size] <= budget]
    flight = min(affordable, key=lambda row: (row[defects] / row[size],
                                               row[effort] / row[size]))
    print(f"We used the {len(peers)} reviewed projects rated high or higher for "
          "required reliability as flight analogues.")
    print(f"With no planned size or approved budget supplied, the budget proxy is "
          f"their median of {budget:.2f} staff-months per thousand lines.")
    show(flight)
    print(f"Its required reliability was rated {RATINGS[flight[at['rely']]]}.")
    print(f"This precedent had the fewest defects per thousand lines within that "
          f"limit ({flight[defects] / flight[size]:.2f} defects and "
          f"{flight[effort] / flight[size]:.2f} staff-months per thousand lines).")
    print("Use the setup as a planning precedent and verify the estimates against "
          "the flight project's scope, approved budget and assurance requirements.")


if __name__ == "__main__":
    main()
