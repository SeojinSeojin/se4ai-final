"""Explain a NASA93 budget screening decision using historical analogues."""

from pathlib import Path
from statistics import median, quantiles

import ezr


NEIGHBORS = 5
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
DRIVERS = {
    "prec": "similarity to work the team has done before",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size relative to software size",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation",
    "time": "execution time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite development support",
    "sced": "schedule constraint",
}


def closest(history, proposal, id_at):
    """Return the closest historical rows, breaking ties by project ID."""
    return sorted(
        history.rows,
        key=lambda row: (ezr.xdist(history, proposal, row), row[id_at]),
    )[:NEIGHBORS]


def estimate(matches, at):
    return median(row[at] for row in matches)


def main():
    data = ezr.csv(str(Path(__file__).resolve().parent / "data" / "nasa93dem.csv"))
    names = next(data)
    id_at, size_at, effort_at, defects_at = (
        names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )

    # Reserve every fifth record before fitting or choosing a demonstration case.
    history = ezr.Tbl([names])
    proposals = []
    for index, row in enumerate(data):
        if index % 5 == 0:
            proposals.append(row)
        elif row[effort_at] != "?" and row[defects_at] != "?":
            ezr.addRow(history, row)

    historical_efforts = [row[effort_at] for row in history.rows]
    effort_limit = quantiles(historical_efforts, n=4, method="inclusive")[2]
    for proposal in proposals:
        matches = closest(history, proposal, id_at)
        effort = estimate(matches, effort_at)
        defects = estimate(matches, defects_at)
        if effort > effort_limit:
            break
    else:
        print("No held-out proposal exceeded the demonstration effort cutoff.")
        return

    print(f"Budget review for proposal {proposal[id_at]} (a held-out NASA93 project)")
    print(f"Estimated effort: {effort:,.1f} staff-months.")
    print(f"Estimated defects: {defects:,.0f}.")
    print(f"The estimates are medians from the {NEIGHBORS} closest of "
          f"{len(history.rows)} past projects.")
    print("We compare planning ratings only. Unknown ratings count as differences, "
          "and lower project IDs break ties.")

    print("\nWhy the effort estimate is high")
    print(f"The middle effort among comparable projects was {effort:,.1f} "
          f"staff-months, versus {median(historical_efforts):,.1f} across the archive.")
    patterns = []
    for col in history.x:
        rating = proposal[col.at]
        if rating == "?":
            continue
        same = [row[effort_at] for row in history.rows if row[col.at] == rating]
        other = [row[effort_at] for row in history.rows if row[col.at] not in (rating, "?")]
        if min(len(same), len(other)) < NEIGHBORS:
            continue
        same_effort, other_effort = median(same), median(other)
        if same_effort > other_effort:
            patterns.append((same_effort - other_effort, col.txt, rating,
                             same_effort, other_effort, len(same), len(other)))

    for _, driver, rating, same_effort, other_effort, same_n, other_n in sorted(
        patterns, reverse=True
    )[:3]:
        print(f"  {DRIVERS.get(driver, driver).capitalize()} is rated "
              f"{RATINGS.get(rating, rating)}. The {same_n} past projects with "
              f"that rating had a median of {same_effort:,.1f} staff-months, "
              f"versus {other_effort:,.1f} across {other_n} with other known ratings.")
    if patterns:
        print("These archive-wide comparisons give context for the proposal's "
              "ratings. Other project differences can also affect effort.")

    print("\nRecommendation: reject as submitted under the demonstration rule.")
    print("The rule rejects when estimated effort exceeds the historical upper-quartile "
          f"cutoff of {effort_limit:,.1f} staff-months.")
    print("\nClosest past projects and their recorded outcomes")
    print(f"{'Project':>7}  {'Rating matches':>14}  {'Staff-months':>12}  "
          f"{'Defects':>8}  {'Size (KLOC)':>11}")
    for row in matches:
        agreements = sum(
            proposal[col.at] != "?" and proposal[col.at] == row[col.at]
            for col in history.x
        )
        size = row[size_at]
        size_text = "unknown" if size == "?" else f"{size:,.1f}"
        print(f"{row[id_at]:>7}  {f'{agreements}/{len(history.x)}':>14}  "
              f"{row[effort_at]:>12,.1f}  {row[defects_at]:>8,}  {size_text:>11}")
    print("KLOC means thousands of lines of code. The table reports delivered size "
          "for context.")


if __name__ == "__main__":
    main()
