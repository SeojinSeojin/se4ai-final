"""Compare budget estimates and staffing advice on held-out NASA93 projects."""

from pathlib import Path
from random import Random
from statistics import mean

import ezr
from demo_nasa93_04_flow import TARGETS, estimates
from demo_nasa93_05_blame import RATING_ORDER


SIZE = "Kloc+"
FOLDS = 5


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    names = table.names
    size, effort, defects, analyst, programmer = map(
        names.index, (SIZE, *TARGETS, "acap", "pcap")
    )
    features = (SIZE, *(column.txt for column in table.x))
    ranks = {rating: rank for rank, rating in enumerate(RATING_ORDER)}
    records = [(number, row) for number, row in enumerate(table.rows, 1)
               if all(row[i] != "?" for i in (size, effort, defects))
               and row[size] > 0]
    Random(93).shuffle(records)
    errors = ([], [])
    selections = ([], [])
    staffing_ties = 0

    for fold in range(FOLDS):
        test = records[fold::FOLDS]
        train = [record for i, record in enumerate(records) if i % FOLDS != fold]
        forecasts = dict(zip(
            (number for number, _ in test),
            zip(*estimates(names, train, test, features)),
        ))
        size_only, _ = estimates(names, train, test, (SIZE,))
        for (number, row), baseline in zip(test, size_only):
            errors[0].append(abs(row[effort] - forecasts[number][0]))
            errors[1].append(abs(row[effort] - baseline))

        # Scale the two forecast rates using training data only.
        typical_effort = mean(row[effort] / row[size] for _, row in train)
        typical_defects = mean(row[defects] / row[size] for _, row in train)

        def forecast_score(record):
            number, row = record
            staff_months, bugs = forecasts[number]
            return (staff_months / typical_effort + bugs / typical_defects) / row[size]

        def staffing_score(record):
            _, row = record
            return ranks[row[analyst]] + ranks[row[programmer]]

        by_size = sorted(test, key=lambda record: (record[1][size], record[0]))
        for first, second in zip(by_size[::2], by_size[1::2]):
            if (second[1][size] > 2 * first[1][size]
                    or any(row[i] not in ranks for _, row in (first, second)
                           for i in (analyst, programmer))):
                continue
            pair = (first, second)
            staffing_ties += staffing_score(first) == staffing_score(second)
            picks = (min(pair, key=lambda item: (forecast_score(item), item[0])),
                     min(pair, key=lambda item: (-staffing_score(item), item[0])))
            for results, (_, row) in zip(selections, picks):
                results.append((row[effort] / row[size], row[defects] / row[size]))

    print(f"We tested on {len(records)} NASA93 projects in five groups. Every forecast "
          "used projects from the other four groups.")
    print("\nDoes adding project ratings beat estimating effort from code size alone?")
    full_error, size_error = map(mean, errors)
    print(f"Average miss in staff-months: {full_error:,.1f} using size and project "
          f"ratings, versus {size_error:,.1f} using size alone. Both rules use the "
          "median effort of their closest historical matches.")
    if full_error == size_error:
        print("The rules tied.")
    else:
        better = full_error < size_error
        print(f"{'Yes' if better else 'No'}. Adding ratings made the average miss "
              f"{abs(full_error - size_error):,.1f} staff-months "
              f"{'smaller' if better else 'larger'}.")

    print("\nDoes our advice beat picking the top-rated people?")
    if not selections[0]:
        print("There were too few eligible project pairs to compare the rules.")
        return
    print(f"Each rule picked one project from each of {len(selections[0])} held-out "
          "pairs. The projects in a pair differed in code size by at most a factor of two.")
    print("Our advice picked the lower combined forecast of effort and defects per "
          "thousand lines, giving each measure equal weight relative to its training "
          "average. The staffing rule picked the higher combined analyst and "
          f"programmer rating. It had {staffing_ties} ties. Both rules break ties "
          "by file order.")

    advice, staffing = [tuple(map(mean, zip(*results))) for results in selections]
    for label, (months, bugs) in (("Our advice", advice), ("Top-rated people", staffing)):
        print(f"{label} averaged {months:.2f} staff-months and {bugs:.2f} "
              "estimated defects per thousand lines.")
    if advice == staffing:
        print("The rules tied on both measures.")
    elif all(a <= b for a, b in zip(advice, staffing)):
        print("Yes. Our picks improved at least one measure and matched or improved the other.")
    elif all(a >= b for a, b in zip(advice, staffing)):
        print("No. The staffing rule matched or beat our advice on both measures.")
    else:
        better, worse = ("effort", "estimated defects") if advice[0] < staffing[0] else (
            "estimated defects", "effort"
        )
        print(f"The result was mixed. Our picks did better on {better} and worse on {worse}.")
    print("This compares past projects. It cannot show what would happen if Morgan "
          "reassigned staff on a new project. The defect figures are expert estimates.")


if __name__ == "__main__":
    main()
