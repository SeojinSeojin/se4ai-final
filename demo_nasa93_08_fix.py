"""Find minimum-cost rating improvements for two illustrative NASA93 cases."""

from math import log
from pathlib import Path
from statistics import median

import ezr


RATINGS = ("vl", "l", "n", "h", "vh", "xh")
RATING_NAMES = ("very low", "low", "nominal", "high", "very high", "extra high")
LEVERS = {
    "pmat": "development process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "experience with this kind of application",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
}


def estimate(table, profile, peers, size_at, outcome_at):
    """Scale the five closest peers' median outcome rate to the case size."""
    size = profile[size_at]
    closest = sorted(
        peers,
        key=lambda peer: (
            ezr.xdist(table, profile, peer),
            abs(log(peer[size_at] / size)),
        ),
    )[:5]
    return size * median(peer[outcome_at] / peer[size_at] for peer in closest)


def smallest_fix(table, profile, peers, size_at, outcome_at, target):
    """Test every observed one-step improvement, the minimum positive cost."""
    best = None
    for col in table.x:
        if col.txt not in LEVERS or profile[col.at] not in RATINGS:
            continue
        current = RATINGS.index(profile[col.at])
        if current + 1 == len(RATINGS) or RATINGS[current + 1] not in col.has:
            continue
        revised = profile.copy()
        revised[col.at] = RATINGS[current + 1]
        prediction = estimate(table, revised, peers, size_at, outcome_at)
        if prediction <= target and (best is None or prediction < best[0]):
            best = prediction, LEVERS[col.txt], current
    return best


def explain_case(table, case_id, outcome, quality=False):
    size_at = table.names.index("Kloc+")
    outcome_at = table.names.index(outcome)
    id_at = table.names.index("idX")
    profile = next(row for row in table.rows if row[id_at] == case_id)
    size = profile[size_at]
    peers = [
        row for row in table.rows
        if row is not profile
        and row[size_at] != "?"
        and 2 / 3 <= row[size_at] / size <= 1.5
        and row[outcome_at] != "?"
    ]
    rates = sorted(row[outcome_at] / row[size_at] for row in peers)
    if quality:
        target = size * rates[(len(rates) - 1) // 4]
        units = "defects"
        benchmark = "the cutoff for the lowest-defect quarter of peers by defects per line"
        digits = 0
    else:
        target = size * median(rates)
        units = "staff-months"
        benchmark = "the median peer effort per line"
        digits = 1

    baseline = estimate(table, profile, peers, size_at, outcome_at)
    print(f"  Example project {case_id}, {size:g} thousand lines of code, "
          f"{len(peers)} similar-sized peers.")
    print(f"  Current estimate: {baseline:,.{digits}f} {units}. "
          f"Target: {target:,.{digits}f} {units}, based on {benchmark}.")
    if baseline <= target:
        print("  The current estimate already meets the target.")
        return

    fix = smallest_fix(table, profile, peers, size_at, outcome_at, target)
    if fix is None:
        print("  No single rating-step improvement tested meets the target.")
        return
    prediction, lever, current = fix
    print(f"  Raise {lever} from {RATING_NAMES[current]} "
          f"to {RATING_NAMES[current + 1]}.")
    print(f"  Revised estimate: {prediction:,.{digits}f} {units}. "
          "One rating step is the smallest possible change on this scale.")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    print("NASA93 examples using historical project profiles and peer-based targets.")
    print()
    print("What is the smallest change that brings the proposal within budget?")
    explain_case(table, 24, "Effort-")
    print()
    print("What is the cheapest change that brings the team in line with the best?")
    explain_case(table, 19, "Defects-", quality=True)
    print()
    print("Each estimate holds scope and other ratings fixed and uses the five "
          "closest historical profiles within the size band.")
    print("Each rating step counts equally because NASA93 has no implementation "
          "prices. The estimates reflect historical associations.")


if __name__ == "__main__":
    main()
