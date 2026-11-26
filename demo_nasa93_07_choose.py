"""Compare NASA team and process setups with a limited outcome review."""

from collections import defaultdict
from random import Random
from statistics import median

from demo_marketing_01_remember import percentile_ranks, read_moot
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE
from demo_nasa93_04_flow import benchmarks
from demo_nasa93_05_blame import LEVELS


FILES_PER_GROUP = 3


def setup_name(setup):
    team, maturity = setup
    return f"{LEVELS[team]} team cohesion, {LEVELS[maturity]} process maturity"


def rates(rows):
    return tuple(median(row[target] / row[SIZE] for row in rows)
                 for target in (EFFORT, BUGS))


def main():
    projects = list(read_moot(DATA))
    groups = defaultdict(list)
    for _, row in projects:
        setup = row["team"], row["pmat"]
        reliability = (row["rely"] or "").strip()
        if all(level in LEVELS for level in setup) and reliability in LEVELS:
            groups[setup, reliability in {"h", "vh", "xh"}].append(row)

    random = Random(7)
    reviewed = 0
    overall = defaultdict(list)
    flight = defaultdict(list)
    for (setup, high_reliability), records in sorted(groups.items()):
        sample = random.sample(records, min(FILES_PER_GROUP, len(records)))
        reviewed += len(sample)
        usable = [row for row in sample if row[SIZE] is not None and row[SIZE] > 0
                  and row[EFFORT] is not None and row[BUGS] is not None]
        overall[setup].extend(usable)
        if high_reliability:
            flight[setup].extend(usable)

    print(f"Reviewed outcomes from {reviewed} of {len(projects)} archived projects, "
          "using up to three randomly selected files per setup and reliability group.")
    print("Every comparable setup had very high team cohesion, so the archive "
          "supports a choice of process maturity only.")

    print("\n1. Best overall setup")
    scores = {setup: (median(row[SIZE] for row in rows), *rates(rows))
              for setup, rows in overall.items() if rows}
    if scores:
        ranks = [percentile_ranks(direction * values[index] for values in scores.values())
                 for index, direction in enumerate((1, -1, -1))]

        def score(setup):
            size, effort, defects = scores[setup]
            return ranks[0][size] + ranks[1][-effort] + ranks[2][-defects]

        winner = max(scores, key=score)
        size, effort, defects = scores[winner]
        print(f"Choose {setup_name(winner)}. Across {len(overall[winner])} reviewed projects, "
              f"the medians were {size:g} thousand lines delivered, {effort:.2f} staff-months "
              f"and {defects:.1f} defects per thousand lines.")
        print("The ranking gives equal weight to more code delivered, lower staffing "
              "per thousand lines and fewer defects per thousand lines.")
    else:
        print("The reviewed files had no complete results.")

    print("\n2. Fewest defects within budget for a flight project")
    print("The archive has no flight label. Projects rated high or above for required "
          "reliability serve as the comparison group.")
    references = [row for rows in flight.values() for row in rows]
    if len(references) < 2:
        print("Too few complete high-reliability files to set a staffing benchmark.")
        return

    (budget, _), _ = benchmarks(references)
    print(f"With no budget supplied, the planning cap is {budget:.2f} staff-months "
          "per thousand lines, the median for the reviewed high-reliability projects.")
    eligible = [(defects, effort, setup) for setup, rows in flight.items() if rows
                for effort, defects in [rates(rows)] if effort <= budget]
    if eligible:
        defects, effort, winner = min(eligible)
        print(f"Choose {setup_name(winner)}. The lowest median defect rate within the cap "
              f"was {defects:.1f} per thousand lines, with {effort:.2f} staff-months "
              f"per thousand lines across {len(flight[winner])} comparable projects.")
        print("These figures are planning estimates from a small historical sample. "
              "Use the proposed code size and actual staffing cap for sign-off.")
    else:
        print("None of the reviewed setups met the planning cap.")


if __name__ == "__main__":
    main()
