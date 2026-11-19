"""Screen NASA records for possible entry errors and unusual peer effort."""

from statistics import median

import ezr
from demo_marketing_02_guess import nearest
from demo_nasa93_01_remember import DATA
from demo_nasa93_05_blame import rates


TYPO_MULTIPLE = 10
SIZE_FACTOR = 3
MIN_PEERS = 5
MAX_PEERS = 10
EFFORT_MULTIPLE = 2


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    project, size, effort = map(table.names.index, ("idX", "Kloc+", "Effort-"))
    features = tuple(col.txt for col in table.x)
    typical_rate = median(rate for _, _, rate in rates(table, "Effort-") if rate > 0)
    limit = TYPO_MULTIPLE * typical_rate

    print("Which records should we check for possible typos?")
    print(f"  Review nonpositive code size or effort, or effort above {limit:,.1f} "
          f"staff-months per 1,000 lines ({TYPO_MULTIPLE} times the historical median).")
    clean = []
    flagged = missing = 0
    for row in table.rows:
        lines, actual = row[size], row[effort]
        if "?" in (lines, actual):
            missing += 1
            continue
        if lines <= 0 or actual <= 0:
            reason = "nonpositive size or effort"
        elif actual / lines > limit:
            reason = f"{actual / lines:,.1f} staff-months per 1,000 lines"
        else:
            clean.append(row)
            continue
        flagged += 1
        print(f"  Project {row[project]} — {actual:,} staff-months for "
              f"{lines:,} thousand lines ({reason}).")
    print(f"  {flagged} of {len(table.rows)} records flagged. Check the source records before changing any values.")

    print("\nWhich projects used far more or far less effort than similar projects?")
    print(f"  For each project, take up to {MAX_PEERS} other projects with the closest planning")
    print(f"  ratings and code sizes between one-third and three times its size.")
    print("  Multiply the peers’ median effort per 1,000 lines by the project’s own size.")
    print(f"  Report effort at least {EFFORT_MULTIPLE} times or at most half that benchmark.")
    more, less = [], []
    sparse = 0
    for row in clean:
        lines, actual = row[size], row[effort]
        peers = [other for other in clean if other[project] != row[project]
                 and lines / SIZE_FACTOR <= other[size] <= lines * SIZE_FACTOR]
        if len(peers) < MIN_PEERS:
            sparse += 1
            continue
        _, nearby = nearest(table.names, peers, row, features, ("Effort-",))
        matched = [peers[match[-1]] for match in nearby[:MAX_PEERS]]
        benchmark = lines * median(other[effort] / other[size] for other in matched)
        ratio = actual / benchmark
        result = (ratio, row[project], actual, benchmark, len(matched))
        if ratio >= EFFORT_MULTIPLE:
            more.append(result)
        elif ratio <= 1 / EFFORT_MULTIPLE:
            less.append(result)

    print(f"  Excluded {flagged} for possible typos, {missing} for missing size or effort, "
          f"and {sparse} with fewer than {MIN_PEERS} peers.")
    for label, results in (("More", more), ("Less", less)):
        print(f"\n  {label} effort ({len(results)} projects)")
        for ratio, identifier, actual, benchmark, count in sorted(
                results, key=lambda result: result[0], reverse=(label == "More")):
            print(f"    Project {identifier} — {actual:,.1f} vs. {benchmark:,.1f} staff-months "
                  f"({ratio:.2f} times benchmark, {count} peers).")


if __name__ == "__main__":
    main()
