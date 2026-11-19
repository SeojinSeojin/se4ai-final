"""Replay NASA93 budget estimates and compare two staffing selection rules."""

from pathlib import Path
from statistics import mean, median

import ezr
from demo_nasa93_02_guess import OUTCOMES
from demo_nasa93_06_justify import closest
from demo_nasa93_08_fix import LEVEL


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    year, size, effort, defects, analyst, programmer = map(
        table.names.index, ("YearX", "Kloc+", *OUTCOMES, "acap", "pcap")
    )
    rows = [row for row in table.rows
            if all(row[at] != "?" for at in (year, size, effort, defects))
            and row[size] > 0]
    history = ezr.clone(table, [row for row in rows if row[year] <= 1980])
    history.x.append(history.cols[size])
    test = [row for row in rows if row[year] > 1980]
    print(f"NASA93 replay: {len(history.rows)} projects through 1980 inform the "
          f"comparison on {len(test)} later projects.")
    print("Recorded code size stands in for planned size.")

    def rates(row):
        return row[effort] / row[size], row[defects] / row[size]

    typical = tuple(map(median, zip(*(rates(row) for row in history.rows))))
    peers = [closest(history, row) for row in test]
    size_error = mean(abs(row[size] * typical[0] - row[effort]) for row in test)
    match_error = mean(abs(mean(peer[effort] for peer in matches) - row[effort])
                       for row, matches in zip(test, peers))

    print("\nDoes our effort estimate beat your code-size rule?")
    print(f"  Size alone (the historical median staff-months per thousand lines "
          f"times project size) missed by {size_error:,.1f} staff-months on average.")
    print(f"  Averaging the effort of {len(peers[0])} earlier projects matched on size "
          f"and project ratings missed by {match_error:,.1f} staff-months on average.")
    if match_error == size_error:
        print("  Tie on average absolute error.")
    else:
        answer = "Yes" if match_error < size_error else "No"
        print(f"  {answer}. The average miss was "
              f"{abs(size_error - match_error):,.1f} staff-months "
              f"{'smaller' if answer == 'Yes' else 'larger'} with project ratings.")

    def advice(matches):
        # Give the two predicted rates equal weight relative to historical medians.
        return sum(mean(values) / scale
                   for values, scale in zip(zip(*map(rates, matches)), typical))

    def capability(row):
        return LEVEL[row[analyst]] + LEVEL[row[programmer]]

    candidates = [(row, matches) for row, matches in zip(test, peers)
                  if row[analyst] in LEVEL and row[programmer] in LEVEL]
    count = max(1, len(candidates) // 4)
    print("\nDoes the staffing advice beat choosing the highest-rated people?")
    print(f"  Each rule shortlists {count} of the same {len(candidates)} later project "
          "setups. The staffing rule adds the analyst and programmer rating levels. "
          "The advice favors low expected effort and defects per thousand lines "
          "based on similar earlier projects, with equal weight relative to historical medians.")
    results = []
    for label, key in (
        ("Project-based advice", lambda item: advice(item[1])),
        ("Highest-rated people", lambda item: -capability(item[0])),
    ):
        shortlist = sorted(candidates, key=key)[:count]
        staffing, bugs = map(mean, zip(*(rates(row) for row, _ in shortlist)))
        results.append((staffing, bugs))
        print(f"  {label} averaged {staffing:,.2f} staff-months and "
              f"{bugs:,.2f} recorded defects per thousand lines.")

    advised, top = results
    for unit, a, b in zip(("staff effort", "recorded defects"), advised, top):
        verdict = "lower" if a < b else "higher" if a > b else "the same"
        print(f"  With the advice, {unit} per thousand lines was {verdict}.")
    print("  This compares outcomes of existing setups. It cannot tell us what "
          "would happen if Morgan reassigned people on the same project.")


if __name__ == "__main__":
    main()
