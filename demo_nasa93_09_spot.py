"""Spot questionable NASA93 entries and unusually high or low project effort."""

from math import isfinite, log
from statistics import median, quantiles

from demo_marketing_02_guess import make_neighbor_finder
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_moot
from demo_nasa93_05_blame import LEVELS, RATINGS
from demo_nasa93_07_choose import rating
from demo_nasa93_08_fix import NEARBY


STEPS = {level: step for step, level in enumerate(LEVELS)}


def review_records(projects):
    print("\nWhich records should we check for possible typos?")
    print("Check missing or invalid size, effort and defect counts, and unusually high "
          "staff-months per thousand lines of code. Verify the recorded values and units "
          "against the source. High effort can reflect real work.")
    rates = [row["effort_rate"] for row in projects if "effort_rate" in row]
    limit = float("inf")
    if len(rates) > 1:
        lower, _, upper = quantiles(rates, method="inclusive")
        limit = upper + 3 * (upper - lower)
        print(f"The high-rate cutoff is {limit:.2f} staff-months per thousand lines "
              "(upper quartile plus three times the middle-half spread).")

    flagged = set()
    for row in projects:
        reasons = []
        for key, label in ((SIZE, "size"), (EFFORT, "effort"), (DEFECTS, "defect count")):
            value = row[key]
            if value is None:
                reasons.append(f"missing {label}")
            elif (not isfinite(value) or value < 0
                  or (value % 1 if key == DEFECTS else value == 0)):
                reasons.append(f"invalid {label} ({value:g})")
        if row.get("effort_rate", 0) > limit:
            reasons.append(f"{row[EFFORT]:,g} staff-months for {row[SIZE]:g} thousand lines "
                           f"({row['effort_rate']:.2f} per thousand lines)")
        if reasons:
            flagged.add(row["record"])
            print(f"  Record {row['record']} — " + ", ".join(reasons))

    print(f"{len(flagged)} of {len(projects)} records flagged for review.")
    return flagged


def compare_effort(projects, flagged):
    print("\nWhich projects used far more or far less effort than similar projects?")
    eligible = [row for row in projects if "effort_rate" in row]
    if len(eligible) <= NEARBY:
        print(f"At least {NEARBY + 1} projects with positive size and effort are needed.")
        return

    features = ("log_size", *(key for key in RATINGS
                              if len({row[key] for row in eligible if row[key] is not None}) > 1))
    nearby = make_neighbor_finder(eligible, features, "effort_rate")
    comparisons = []
    for row in eligible:
        peers = [(record, rate) for _, record, rate in nearby(row)
                 if record != row["record"]][:NEARBY]
        typical = row[SIZE] * median(rate for _, rate in peers)
        comparisons.append((row[EFFORT] / typical, typical, row, peers))

    print(f"Compared {len(eligible)} of {len(projects)} projects with usable size and effort. "
          f"For each project, we pick {NEARBY} other projects by relative size and available "
          "ratings such as complexity, reliability and team capability. We apply their "
          "median effort per thousand lines to the project's own size.")
    print("The lists show at least twice or at most half the peer estimate, largest "
          "proportional gaps first. Effort figures are in staff-months. "
          "An asterisk marks a record flagged above. Usable flagged values remain in the comparisons.")

    for label, group in (
        ("Far more effort", sorted((item for item in comparisons if item[0] >= 2),
                                  key=lambda item: -item[0])),
        ("Far less effort", sorted((item for item in comparisons if item[0] <= 0.5),
                                  key=lambda item: item[0])),
    ):
        print(f"\n{label}")
        if not group:
            print("  No projects met this cutoff.")
        for ratio, typical, row, peers in group:
            record = row["record"]
            mark = "*" if record in flagged else ""
            peer_ids = ", ".join(str(peer) for peer, _ in peers)
            print(f"  Record {record}{mark} — {row[EFFORT]:,.1f} actual, {typical:,.1f} "
                  f"peer estimate ({ratio:.2f}x, {row[EFFORT] - typical:+,.1f} gap). "
                  f"Peers {peer_ids}.")


def main():
    print("NASA93 effort review. Record numbers count data rows starting at 1 below the header.")
    projects = []
    for record, row in enumerate(read_moot(DATA), start=1):
        project = dict(row, record=record)
        project.update({key: STEPS.get(rating(row, key)) for key in RATINGS})
        if all(value is not None and isfinite(value) and value > 0
               for value in (row[SIZE], row[EFFORT])):
            project["log_size"] = log(row[SIZE])
            project["effort_rate"] = row[EFFORT] / row[SIZE]
        projects.append(project)

    flagged = review_records(projects)
    compare_effort(projects, flagged)


if __name__ == "__main__":
    main()
