"""Select historical NASA software setups with a limited outcome review."""

import random
from statistics import quantiles

import ezr
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_04_flow import GOALS
from demo_nasa93_05_blame import LABELS


REVIEW_BUDGET = 16
SETUP = ("team", "pmat", "resl", "acap", "pcap", "pcon", "apex",
         "plex", "ltex", "tool", "site", "sced")


def show_project(header, row, size, effort, defects):
    print(f"  Project {row[0]} delivered {row[size]:,g} thousand lines in "
          f"{row[effort]:,g} staff-months and recorded {row[defects]:,g} defects.")
    for field in SETUP:
        rating = row[header.index(field)]
        print(f"    {LABELS[field].capitalize()} — {RATINGS.get(rating, rating)}")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    size, effort, defects = map(header.index, ("Kloc+", *GOALS))
    reliability = header.index("rely")
    archive = {}
    index = ezr.Tbl([header])
    for row in source:
        archive[row[0]] = row
        card = row.copy()
        for goal in index.y:
            card[goal.at] = "?"
        ezr.addRow(index, card)

    opened = {}

    def review(card):
        project = card[0]
        if project not in opened:
            opened[project] = archive[project]
        return opened[project]

    random.seed(42)
    reviewed = ezr.acquire(index, cap=REVIEW_BUDGET, label=review)
    evidence = ezr.clone(index, reviewed)
    best = min(reviewed, key=lambda row: ezr.ydist(evidence, row))

    print("Which team and process setup gave the best overall results?")
    print("  The CSV lets us simulate opening archived outcome files.")
    print(f"  Start with the setup from project {best[0]}. We reviewed outcomes for "
          f"{len(opened)} of {len(index.rows)} projects, starting with a random few "
          "and using project ratings to target later lookups.")
    print("  This was the best balance among reviewed projects, giving equal weight "
          "to more delivered code, less effort and fewer defects after scaling.")
    show_project(header, best, size, effort, defects)

    print("\nWhich setup should we consider for a safety-critical flight project?")
    print("  We used the very-high required reliability rating as a proxy for "
          "safety-critical flight work. The archive has no flight or ground label.")
    before = len(opened)
    flight = [review(card) for card in index.rows if card[reliability] == "vh"]
    budget = quantiles([row[effort] for row in flight], method="inclusive")[2]
    eligible = [row for row in flight if row[effort] <= budget]
    safest = min(eligible, key=lambda row: (row[defects], row[effort]))
    print(f"  We reviewed all {len(flight)} matching projects, opening "
          f"{len(opened) - before} more files for {len(opened)} total across both decisions.")
    print(f"  With no approved budget supplied, we used the 75th percentile of historical "
          f"effort as a planning cutoff of {budget:,.1f} staff-months. "
          f"{len(eligible)} projects were within it.")
    print(f"  Start with project {safest[0]}'s setup. It had the fewest recorded "
          "defects among projects within that cutoff.")
    show_project(header, safest, size, effort, defects)
    print("  Use this as a precedent for comparable scope. The figures are historical "
          "outcomes and give no estimate of the new project's failure risk.")


if __name__ == "__main__":
    main()
