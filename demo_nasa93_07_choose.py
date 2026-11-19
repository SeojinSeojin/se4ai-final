"""Choose NASA software precedents for overall delivery and critical reliability."""

from random import seed
from statistics import median

import ezr
from demo_nasa93_05_blame import LABELS, LEVELS


LOOKUP_CAP = 12
SETUP_FIELDS = ("team", "pmat", "resl", "acap", "pcap", "apex", "tool", "sced")


def show(projects, row):
    project, size, effort, defects = (
        row[projects.names.index(name)]
        for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    print(f"  Use project {project} as the precedent. It delivered {size:,g} thousand "
          f"lines of code in {effort:,g} staff-months with {defects:,g} recorded defects.")
    for field in SETUP_FIELDS:
        rating = row[projects.names.index(field)]
        print(f"    {LABELS[field].capitalize()} rated {LEVELS.get(rating, rating)}.")


def main():
    source = ezr.csv("data/nasa93dem.csv")
    names = next(source)
    archive = list(source)
    goals = [col.at for col in ezr.Tbl([names]).y]
    pool = ezr.Tbl([names, *[
        ["?" if at in goals else value for at, value in enumerate(row)]
        for row in archive
    ]])
    files = dict(zip(map(id, pool.rows), archive))
    looked_up = set()

    def lookup(profile):
        looked_up.add(id(profile))
        return files[id(profile)]

    seed(42)
    reviewed = ezr.clone(pool, ezr.acquire(pool, cap=LOOKUP_CAP, label=lookup))
    best = min(reviewed.rows, key=lambda row: ezr.ydist(reviewed, row))
    print("Which team and process setup offers the best overall results?")
    print(f"  The search opened {len(looked_up)} of {len(archive)} project files in this "
          "simulation. After four random examples, it favored profiles like the better performers.")
    print("  The winner among files opened balances more code delivered, fewer staff-months "
          "and fewer defects, giving each measure equal weight after scaling.")
    show(pool, best)

    print("\nWhich setup should we use for a flight project with a tight budget?")
    reliability, size, effort, defects = map(
        names.index, ("rely", "Kloc+", "Effort-", "Defects-")
    )
    critical = [row for row in archive if row[reliability] == "vh"
                and all(row[at] != "?" for at in goals) and row[size] > 0]
    typical_size = median(row[size] for row in critical)
    low, high = typical_size / 2, typical_size * 2
    peers = [row for row in critical if low <= row[size] <= high]
    budget = median(row[effort] for row in peers)
    affordable = [row for row in peers if row[effort] <= budget]
    best = min(affordable, key=lambda row: (row[defects], row[effort]))
    print("  Use very high required reliability as the flight proxy. For a project near "
          f"{typical_size:,g} thousand lines, compare the {len(peers)} very-high-reliability "
          f"projects between {low:,g} and {high:,g} thousand lines.")
    print(f"  With no approved budget supplied, use the comparable projects' median of "
          f"{budget:,g} staff-months as the cap. Of the {len(affordable)} within that cap, "
          "this precedent recorded the fewest defects.")
    show(pool, best)
    print("  These are observed results from a small historical comparison. "
          "Use the new project's planned size and approved budget before signing off.")


if __name__ == "__main__":
    main()
