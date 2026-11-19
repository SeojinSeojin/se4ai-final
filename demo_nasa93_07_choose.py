"""Choose team and process ratings with a limited archive lookup budget."""

from statistics import mean, median

import ezr
from demo_nasa93_04_flow import DATA, DEMO_LIMITS, TARGETS
from demo_nasa93_05_blame import DRIVERS, RATINGS


SETUP = ("resl", "team", "pmat", "acap", "pcap", "pcon", "apex", "plex", "ltex", "tool")
LOOKUPS = 12
SIZE = "Kloc+"


def groups(node, names, conditions=()):
    """Yield each group with the setup conditions used to reach it."""
    if not node.kids:
        yield node, conditions
        return
    driver = DRIVERS[names[node.at]]
    for child in node.kids:
        ratings = sorted({row[node.at] for row in child.rows})
        options = " or ".join(RATINGS.get(value, value) for value in ratings)
        yield from groups(child, names, (*conditions, f"{options} {driver}"))


def summarize(group):
    node, conditions = group
    print(f"Favor {' and '.join(conditions)}." if conditions
          else "The available records support a single group with no rating distinctions.")
    print(f"Historical evidence from {len(node.rows)} reviewed projects in this group.")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    archive = {line: dict(zip(header, row)) for line, row in enumerate(source, start=2)}
    planned_size = median(record[SIZE] for record in archive.values() if record[SIZE] != "?")
    budget = DEMO_LIMITS[0]
    reviewed = set()

    def study(ids, flight=False):
        goals = TARGETS if flight else (SIZE, *TARGETS)
        table = ezr.Tbl([
            [*SETUP, *goals, "LineX"],
            *([*(archive[key][name] for name in SETUP), *(["?"] * len(goals)), key]
              for key in ids),
        ])

        def lookup(row):
            key = row[-1]
            record = archive[key]
            reviewed.add(key)
            scale = planned_size / record[SIZE] if flight else 1
            return [*row[:len(SETUP)], *(record[name] * scale for name in goals), key]

        labeled = ezr.acquire(table, cap=LOOKUPS, label=lookup)
        training = ezr.clone(table, labeled)
        return list(groups(ezr.tree(training, labeled), training.names))

    overall = study(archive)
    flight = study([key for key, record in archive.items()
                    if record["rely"] in {"h", "vh"}
                    and planned_size / 2 <= record[SIZE] <= planned_size * 2], flight=True)

    print(f"Reviewed effort and defect outcomes from {len(reviewed)} of {len(archive)} "
          "archived projects across both searches.")
    print(f"Each search sampled up to {LOOKUPS} projects, starting at random and then "
          "favoring setups similar to those with better results.")

    print("\n1. Team and process setup for the best overall results")
    print("We give equal weight to delivering more code, using fewer staff-months, "
          "and recording fewer defects, measured relative to the outcomes reviewed.")
    best = min(overall, key=lambda group: group[0].mu)
    summarize(best)
    size, effort, defects = map(mean, zip(*(row[-4:-1] for row in best[0].rows)))
    print(f"The group averaged {size:,.1f} thousand lines delivered, "
          f"{effort:,.0f} staff-months and {defects:,.0f} recorded defects.")

    print("\n2. Setup for a flight project where reliability comes first")
    print("The archive has no flight flag. We use projects with high or very high "
          "required reliability and between half and twice the planned code size.")
    print(f"For an example flight project of {planned_size:g} thousand lines "
          f"(the archive median), we use the earlier demo budget of {budget:,} staff-months. "
          "We scale each analogue’s effort and defects in proportion to code size.")
    estimates = [
        (max(row[-3] for row in node.rows),
         mean(row[-2] for row in node.rows), (node, conditions))
        for node, conditions in flight
    ]
    affordable = [item for item in estimates if item[0] <= budget]
    if affordable:
        effort, defects, best = min(affordable, key=lambda item: (item[1], item[0]))
        summarize(best)
        average_effort = mean(row[-3] for row in best[0].rows)
        print(f"This group had the fewest estimated defects on average ({defects:,.0f}) "
              "among groups where every reviewed project fit the budget after scaling. "
              f"Scaled effort averaged {average_effort:,.0f} staff-months and peaked at {effort:,.0f}.")
    else:
        effort, _, _ = min(estimates, key=lambda item: item[0])
        print(f"No group clears the budget screen. The lowest group maximum "
              f"was {effort:,.0f} adjusted staff-months.")
    print("These are historical associations from small groups. Recorded defect totals "
          "do not establish flight failure risk.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
