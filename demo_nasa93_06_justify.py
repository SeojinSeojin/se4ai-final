"""Explain an effort estimate and a budget recommendation using NASA93 projects."""

from math import log1p
from pathlib import Path
from statistics import median

import ezr


LABELS = {
    "prec": "similar work done before",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size relative to software size",
    "cplx": "software complexity",
    "ruse": "required reusability",
    "docu": "documentation required",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "support for working across sites",
    "sced": "required development schedule",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def effort_path(history, proposal, effort):
    """Find up to two splits that reduce variation in log effort."""
    cohort = [row for row in history.rows if row[effort] != "?"]
    path = []
    for _ in range(2):
        best = None
        for column in history.x:
            if proposal[column.at] == "?":
                continue
            known = [row for row in cohort if row[column.at] != "?"]
            if len(known) != len(cohort):
                continue
            for value, matches in ezr.candidates(column, known):
                groups = ([], [])
                for row in known:
                    groups[0 if matches(row) else 1].append(row)
                if min(map(len, groups)) < 6:
                    continue
                spread = sum(
                    ezr.adds(log1p(row[effort]) for row in group).m2
                    for group in groups
                )
                if best is None or spread < best[0]:
                    best = spread, column, value, matches, groups
        if best is None:
            break
        spread, column, value, matches, groups = best
        if spread >= ezr.adds(log1p(row[effort]) for row in cohort).m2:
            break
        side = 0 if matches(proposal) else 1
        cohort, comparison = groups[side], groups[1 - side]
        path.append((column, value, side == 0, cohort, comparison))
    return cohort, path


def main():
    source = Path(__file__).with_name("data") / "nasa93dem.csv"
    data = ezr.Tbl(ezr.csv(str(source)))
    project_id, size, effort, defects = (
        data.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    example = next(row for row in data.rows if row[project_id] == 85)
    proposal = ["?"] * len(data.names)
    for column in data.x:
        proposal[column.at] = example[column.at]
    history = ezr.clone(data, [row for row in data.rows if row is not example])
    budget, defect_limit = 600, 2000

    cohort, path = effort_path(history, proposal, effort)
    estimate = median(row[effort] for row in cohort)
    print("NASA93 budget review")
    print(f"Illustrative proposal using project 85's planning ratings and {len(history.rows)} past projects.")
    print(f"Example approval limits are {budget:,} staff-months and {defect_limit:,} recorded defects.")
    print()
    print("1. Why do we expect high effort?")
    print(f"Estimated effort is {estimate:,.0f} staff-months, based on the median of "
          f"{len(cohort)} past projects that meet both conditions below.")
    for column, value, matches, group, comparison in path:
        label = LABELS.get(column.txt, column.txt).capitalize()
        rating = RATINGS.get(proposal[column.at], proposal[column.at])
        if isinstance(column, ezr.Sym):
            split = RATINGS.get(value, value)
            condition = f"rated {split}" if matches else f"rated anything other than {split}"
        else:
            condition = f"at most {value}" if matches else f"above {value}"
        typical = median(row[effort] for row in group)
        other = median(row[effort] for row in comparison)
        print(f"- {label} is {rating} for the proposal. Among projects still in the "
              f"comparison, those {condition} took a median of {typical:,.0f} "
              f"staff-months ({len(group)} projects), versus {other:,.0f} "
              f"for the remaining projects ({len(comparison)} projects).")
    print("The ratings identify more expensive groups in this history. "
          "They do not establish what caused the higher effort.")

    neighbors = sorted(
        history.rows, key=lambda row: (ezr.xdist(history, proposal, row), row[project_id])
    )[:5]
    print()
    print("2. Which past projects support the decision?")
    print(f"Closest {len(neighbors)} by planning ratings, with lower project IDs first on ties. "
          "Delivered size is in thousands of lines of code.")
    print(f"{'Project':>7} {'Rating gaps':>12} {'Delivered KLOC':>15} "
          f"{'Staff-months':>13} {'Defects':>9}  Limits exceeded")
    over_limit = 0
    for row in neighbors:
        gaps = sum(ezr.gap(col, proposal[col.at], row[col.at]) != 0 for col in history.x)
        breaches = []
        if row[effort] != "?" and row[effort] > budget:
            breaches.append("effort")
        if row[defects] != "?" and row[defects] > defect_limit:
            breaches.append("defects")
        over_limit += bool(breaches)
        outcomes = [f"{row[at]:,.2f}".rstrip("0").rstrip(".") if row[at] != "?"
                    else "unknown" for at in (size, effort, defects)]
        size_text, effort_text, defect_text = outcomes
        result = ", ".join(breaches) or (
            "unknown" if "?" in (row[effort], row[defects]) else "none"
        )
        print(f"{row[project_id]:>7} {f'{gaps}/{len(history.x)}':>12} {size_text:>15} "
              f"{effort_text:>13} {defect_text:>9}  {result}")
    print(f"{over_limit} of the {len(neighbors)} closest projects exceeded at least one limit.")
    if estimate > budget and over_limit > len(neighbors) / 2:
        print("Recommendation: reject as submitted. The effort estimate exceeds the budget "
              "and most close matches exceeded an approval limit.")
    else:
        print("Recommendation: review further before making a rejection decision.")


if __name__ == "__main__":
    main()
