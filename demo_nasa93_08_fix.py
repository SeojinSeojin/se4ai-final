"""Find small changes suggested by comparable NASA93 projects."""

import ezr
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_04_flow import OUTCOMES
from demo_nasa93_05_blame import LABELS
from demo_nasa93_07_choose import SIZE_MARGIN


EDITABLE = set("resl team pmat acap pcap pcon apex plex ltex tool site".split())
BUDGET_PROJECT, BUDGET = 10, 60
QUALITY_PROJECT = 14


def differences(columns, before, after):
    return [col for col in columns if before[col.at] != after[col.at]]


def describe(columns, before, after):
    return ", ".join(
        f"{LABELS[col.txt]} from {RATINGS[before[col.at]]} to {RATINGS[after[col.at]]}"
        for col in columns
    )


def main():
    history = ezr.Tbl(ezr.csv(str(DATA)))
    project, size, effort, defects, reliability = map(
        history.names.index, ("idX", "Kloc+", *OUTCOMES, "rely")
    )
    rows = {row[project]: row for row in history.rows
            if "?" not in (row[size], row[effort], row[defects]) and row[size] > 0}
    editable = [col for col in history.x if col.txt in EDITABLE]
    context = [col for col in history.x if col.txt not in EDITABLE]

    def density(row):
        return row[defects] / row[size]

    def peers(before):
        for after in rows.values():
            if (after is not before and before[reliability] != "?"
                    and after[reliability] == before[reliability]
                    and abs(after[size] - before[size]) <= SIZE_MARGIN * before[size]
                    and all("?" not in (before[c.at], after[c.at]) for c in history.x)):
                edits = differences(editable, before, after)
                if edits:
                    yield after, edits, differences(context, before, after)

    def report(match, before, action):
        after, edits, other = match
        print(f"  {action} {describe(edits, before, after).lower()}.")
        print(f"  Project {after[project]} delivered {after[size]:g} thousand lines in "
              f"{after[effort]:g} staff-months and recorded {density(after):.2f} "
              "defects per thousand lines.")
        if other:
            print(f"  The comparison also differs in {describe(other, before, after)}.")

    print("Both examples use historical projects as stand-ins. Comparisons hold required "
          f"reliability fixed and allow code size to vary by up to {SIZE_MARGIN:.0%}.")
    print("\nWhat is the smallest change that brings the proposal within budget?")
    before = rows[BUDGET_PROJECT]
    print(f"  Assume a {BUDGET}-staff-month budget. Project {before[project]} delivered "
          f"{before[size]:g} thousand lines in {before[effort]:g} staff-months and "
          f"recorded {density(before):.2f} defects per thousand lines.")
    match = min((item for item in peers(before)
                 if item[0][effort] <= BUDGET and not item[2]),
                key=lambda item: (len(item[1]), item[0][effort], item[0][project]),
                default=None)
    if match:
        print("  This is the fewest rating changes among within-budget peers "
              "with the same project constraints.")
        report(match, before, "Price a staffing option that moves")
        print(f"  That peer used {BUDGET - match[0][effort]:g} staff-months less "
              "than the assumed budget.")
    else:
        print("  No within-budget peer with the same project constraints supports a change.")

    print("\nWhat is the cheapest change toward the best teams' defect rates?")
    before = rows[QUALITY_PROJECT]
    best = sorted(map(density, rows.values()))
    cutoff = best[max(1, len(best) // 4) - 1]
    print(f"  Project {before[project]} delivered {before[size]:g} thousand lines in "
          f"{before[effort]:g} staff-months and recorded {density(before):.2f} "
          f"defects per thousand lines. The cutoff for the lowest quarter is {cutoff:.2f}.")
    print("  With no prices for individual changes, use the fewest rating changes "
          "and then the lowest observed staff-months to rank peers.")
    match = min((item for item in peers(before) if density(item[0]) <= cutoff),
                key=lambda item: (len(item[1]), item[0][effort], item[0][project]),
                default=None)
    if match:
        report(match, before, "Look for a staffing or training option that moves")
    else:
        print("  No comparable project in the lowest quarter supports a change.")
    print("\nThese examples show what historical peers achieved. The effect and "
          "implementation cost of changing the ratings are unknown. Defect counts "
          "cover recorded bugs, and the data has no dates for when they were found.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
