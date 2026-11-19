"""Find historical NASA software setups with a limited outcome-review budget."""

import argparse
import math
from pathlib import Path
import random
from statistics import median

import ezr


GENERAL_REVIEWS = 12
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "unknown",
}
SETUP = {
    "prec": "Previous experience with similar projects",
    "flex": "Development flexibility",
    "resl": "Architecture and risk resolution",
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "rely": "Required reliability",
    "data": "Database size",
    "cplx": "Product complexity",
    "ruse": "Required reusability",
    "docu": "Documentation needs",
    "time": "Execution-time constraint",
    "stor": "Storage constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Personnel continuity",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "site": "Multisite development",
    "sced": "Schedule constraint",
}


def acquire(pool, cap, label):
    """Use ezr's exploration even when the eligible pool is small."""
    if len(pool.rows) <= ezr.the.Start:
        return [label(row) for row in pool.rows[:cap]]
    return ezr.acquire(pool, cap, label)


def describe(row, schema):
    size, effort, defects = (row[schema.names.index(name)]
                             for name in ("Kloc+", "Effort-", "Defects-"))
    print(f"  Project {row[0]} (archive record {row[-1]}) delivered {size} thousand lines of code "
          f"in {effort} staff-months with {defects} recorded defects.")
    settings = [
        (SETUP[col.txt], RATINGS.get(row[col.at], str(row[col.at])))
        for col in schema.x
    ]
    for start in range(0, len(settings), 3):
        print("  " + " | ".join(f"{name} = {value}"
                                for name, value in settings[start:start + 3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, metavar="STAFF_MONTHS",
                        help="flight effort ceiling, defaulting to the median of the first review")
    args = parser.parse_args()
    if args.budget is not None and (not math.isfinite(args.budget) or args.budget <= 0):
        parser.error("--budget must be a positive, finite number")

    random.seed(ezr.the.Seed)
    data = ezr.csv(str(Path(__file__).resolve().parent / "data" / "nasa93dem.csv"))
    names = [*next(data), "FileIndexX"]
    schema = ezr.Tbl([names])
    outcomes = {index: [*row, index] for index, row in enumerate(data, 1)}
    reviewed = {}
    goal_indices = [col.at for col in schema.y]
    profiles = {}
    for project, row in outcomes.items():
        profile = row.copy()
        for at in goal_indices:
            profile[at] = "?"
        profiles[project] = profile

    def review(profile):
        project = profile[-1]
        if project not in reviewed:
            reviewed[project] = outcomes[project]
        return reviewed[project]

    def general_label(profile):
        row = review(profile)
        # Keep incomplete cases out of the final ranking. A bounded numeric
        # representation lets ezr continue acquisition when a goal is absent.
        labeled = row.copy()
        for col in schema.y:
            value = row[col.at]
            if value == "?":
                labeled[col.at] = 0 if col.goal else 1
            else:
                scaled = value / (1 + value)
                labeled[col.at] = scaled
        return labeled

    pool = ezr.clone(schema, list(profiles.values()))
    labeled = acquire(pool, GENERAL_REVIEWS, general_label)
    general_count = len(reviewed)
    complete = [row for row in reviewed.values()
                if all(row[at] != "?" for at in goal_indices)]

    print("Best overall setup with a small file review")
    print(f"  Reviewed {general_count} of {len(profiles)} project files. "
          "After a random start, ezr prioritized profiles similar to stronger projects.")
    if complete:
        complete_keys = {row[-1] for row in complete}
        scored = ezr.clone(schema, [row for row in labeled if row[-1] in complete_keys])
        best = review(min(scored.rows, key=lambda row: ezr.ydist(scored, row)))
        print("  Best balance among the reviewed projects, giving equal weight to "
              "more delivered code, fewer staff-months and fewer defects after scaling.")
        describe(best, schema)
    else:
        print("  The reviewed files have no complete set of outcomes.")
    print("  Every project has very high team cohesion, so this archive cannot "
          "compare cohesion levels.")

    effort_at = names.index("Effort-")
    defects_at = names.index("Defects-")
    rely_at = names.index("rely")
    known_efforts = [row[effort_at] for row in reviewed.values()
                     if row[effort_at] != "?"]
    budget = args.budget
    print("\nFewest defects for a flight project within the effort ceiling")
    if budget is None:
        if not known_efforts:
            print("  No reviewed effort figures are available to set a reference ceiling.")
            return
        budget = median(known_efforts)
        print(f"  Assumed ceiling is {budget:g} staff-months, the median effort "
              "in the first review. Set your own ceiling with --budget.")
    else:
        print(f"  Effort ceiling is {budget:g} staff-months.")
    print("  Very high required reliability is the proxy for flight-critical work "
          "because the archive has no flight/ground label.")

    flight_profiles = [row for row in profiles.values() if row[rely_at] == "vh"]
    # The reliability filter leaves a small enough shortlist to check in full.
    flight_rows = [review(profile) for profile in flight_profiles]
    eligible = [row for row in flight_rows
                if all(row[at] != "?" for at in (effort_at, defects_at))
                and row[effort_at] <= budget]
    print(f"  Reviewed {len(flight_rows)} of {len(flight_profiles)} matching files, "
          f"bringing the total to {len(reviewed)} of {len(profiles)} files.")
    if eligible:
        best = min(eligible, key=lambda row: (row[defects_at], row[effort_at]))
        print(f"  Lowest recorded defect count among the {len(eligible)} reviewed "
              "projects within the ceiling.")
        describe(best, schema)
        print("  Check the new project's scope against this example before using "
              "its effort and defect figures in a budget.")
    else:
        print("  No reviewed project could be verified to meet the ceiling with "
              "a known defect count.")


if __name__ == "__main__":
    main()
