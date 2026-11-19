"""Compare NASA93 effort forecasts and staffing rules on reserved projects."""

from random import Random
from statistics import mean, median

import ezr
from demo_marketing_02_guess import forecasts
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_04_flow import FEATURES, OUTCOMES


PERSONNEL = ("acap", "pcap", "pcon", "apex", "plex", "ltex")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    names[names.index("Kloc+")] = "Kloc"
    history = ezr.Tbl([names, *source])
    size, effort, defects = map(names.index, ("Kloc", *OUTCOMES))
    people = [names.index(name) for name in PERSONNEL]
    rating = {value: rank for rank, value in enumerate(RATINGS)}
    rows = [row for row in history.rows
            if row[size] != "?" and row[size] > 0
            and "?" not in (row[effort], row[defects])
            and all(row[at] in rating for at in people)]
    Random(42).shuffle(rows)
    split = len(rows) // 3
    audit, training = rows[:split], rows[split:]

    def rates(row, values):
        return [value / row[size] for value in values]

    def actual_rates(row):
        return rates(row, (row[effort], row[defects]))

    productivity = median(row[effort] / row[size] for row in training)
    size_error = mean(abs(row[effort] - productivity * row[size]) for row in audit)
    estimates = forecasts(history, training, audit, FEATURES, (OUTCOMES[0],))
    model_error = mean(abs(row[effort] - estimate)
                       for row, (estimate,) in zip(audit, estimates))

    print(f"We built the estimates on {len(training)} completed projects and checked them "
          f"on {len(audit)} separate projects. Recorded code size stands in for planned size.")
    print("\nDoes the effort estimate beat the code-size rule?")
    verdict = "Yes" if model_error < size_error else "No"
    print(f"  {verdict}. The average miss was {model_error:,.1f} staff-months using size "
          f"and project ratings, versus {size_error:,.1f} using size alone.")
    print(f"  The size rule uses {productivity:.1f} staff-months per thousand lines, "
          "the median rate in the training projects.")
    print("  The estimate averages the 25 closest projects by size, complexity, required "
          "reliability, process maturity, and database size rating.")

    # Rate both goals against training data, with equal weight after scaling.
    goals = ezr.Tbl([list(OUTCOMES), *map(actual_rates, training)])
    predictions = forecasts(history, training, audit, (*FEATURES, *PERSONNEL), OUTCOMES)
    advice = {id(row): ezr.ydist(goals, rates(row, values))
              for row, values in zip(audit, predictions)}

    def personnel_score(row):
        return sum(rating[row[at]] for at in people)

    # Both rules get the same number of picks in each code-size band.
    ordered = sorted(audit, key=lambda row: row[size])
    advised, top_rated = [], []
    for band in range(3):
        group = ordered[band * split // 3:(band + 1) * split // 3]
        picks = max(1, len(group) // 3)
        advised.extend(sorted(group, key=lambda row: advice[id(row)])[:picks])
        top_rated.extend(sorted(group, key=personnel_score, reverse=True)[:picks])

    advised_rates, top_rates = [
        tuple(map(mean, zip(*map(actual_rates, group)))) for group in (advised, top_rated)
    ]
    print("\nIs the advice better than staffing every project with top-rated people?")
    print(f"  In a historical check, each rule picked {len(advised)} projects, with equal "
          "numbers from the small, medium, and large size bands.")
    print("  The staffing rule favors the highest combined ratings for analyst and programmer "
          "capability, staff continuity, and application, platform, and language/tool experience.")
    print("  The advice also considers the project ratings and favors lower predicted effort "
          "and fewer predicted defects per thousand lines.")
    for label, new, old in zip(("staff-months", "recorded defects"), advised_rates, top_rates):
        verdict = "better" if new < old else "worse" if new > old else "tied"
        print(f"  The advice did {verdict} on {label} per thousand lines "
              f"({new:,.1f} versus {old:,.1f} for the staffing rule).")
    print("  This compares outcomes for teams that actually did the work. The effect of "
          "assigning top-rated staff to every project remains unknown.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
