"""Compare NASA effort estimates and staffing shortlists on held-out projects."""

from random import Random
from statistics import mean, median

import ezr
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_02_guess import model
from demo_nasa93_09_spot import valid_number


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    size, effort, defects, analyst, programmer = map(
        table.names.index, ("Kloc+", "Effort-", "Defects-", "acap", "pcap")
    )
    goals = ("EffortRate-", "DefectRate-")
    header = [*table.names, *goals]
    header[size] = "Kloc"
    projects = [
        [*row, row[effort] / row[size], row[defects] / row[size]]
        for row in table.rows
        if valid_number(row[size], 0, strict=True)
        and valid_number(row[effort], 0, strict=True)
        and valid_number(row[defects], 0)
    ]
    Random(42).shuffle(projects)
    split = len(projects) // 4
    test, train = projects[:split], projects[split:]
    if not test:
        print("Too few complete project records to compare the rules.")
        return

    features = ["Kloc", *(col.txt for col in table.x)]
    predict = model(header, train, features, goals)
    estimates = {row[0]: predict(row) for row in test}
    typical_rate = median(row[-2] for row in train)
    size_error = mean(abs(typical_rate * row[size] - row[effort]) for row in test)
    model_error = mean(abs(estimates[row[0]][0] * row[size] - row[effort])
                       for row in test)

    print(f"We learned from {len(train)} NASA projects and tested on {len(test)} others.")
    print("\nDoes our effort estimate beat code size alone?")
    print(f"  Code size alone uses {typical_rate:,.1f} staff-months per 1,000 lines, "
          "the median rate in the training projects.")
    print("  Our estimate uses the effort rate of projects with similar code size "
          "and ratings, then multiplies by the proposed size.")
    print(f"  Average absolute budget error was {model_error:,.1f} staff-months "
          f"with our estimate and {size_error:,.1f} with code size alone.")
    if model_error < size_error:
        print("  Yes, our estimate missed by less on average in this test.")
    elif model_error > size_error:
        print("  No, code size alone missed by less on average in this test.")
    else:
        print("  The estimates tied in this test.")

    print("\nIs our advice better than choosing the highest-rated staff?")
    ratings = {rating: step for step, rating in enumerate(RATINGS)}
    candidates = sorted(
        (row for row in test if row[analyst] in ratings and row[programmer] in ratings),
        key=lambda row: row[size],
    )
    if len(candidates) < 4:
        print("  Too few test projects have both staff ratings to compare shortlists.")
        return

    scales = ezr.Tbl([list(goals), *(row[-2:] for row in train)])
    groups = [candidates[start:start + 4] for start in range(0, len(candidates), 4)]
    advice, staffing = [], []
    for group in groups:
        advice.append(min(group, key=lambda row: ezr.ydist(scales, estimates[row[0]])))
        staffing.append(max(group, key=lambda row: ratings[row[analyst]]
                            + ratings[row[programmer]]))

    print(f"  Each rule picks one historical project in each of {len(groups)} "
          "groups of up to four projects of nearby code size.")
    print("  Our advice balances predicted effort and defects per 1,000 lines, "
          "giving them equal weight after scaling on the training projects. "
          "The staffing rule gives analyst and programmer capability equal weight "
          "and picks the highest combined rating available in each group.")
    print("  Average recorded outcomes per 1,000 lines for the picks")
    results = []
    for label, picks in (("Our advice", advice), ("Highest-rated staff", staffing)):
        rates = tuple(mean(row[at] for row in picks) for at in (-2, -1))
        results.append(rates)
        print(f"    {label}: {rates[0]:,.2f} staff-months and {rates[1]:,.2f} defects.")
    comparisons = tuple((a > b) - (a < b) for a, b in zip(*results))
    if comparisons == (0, 0):
        print("  The two rules tied on both measures.")
    elif comparisons == (-1, -1):
        print("  Yes, our picks took less staff time and had fewer defects per 1,000 lines.")
    elif max(comparisons) <= 0:
        print("  Yes, our picks improved at least one measure and matched or improved the other.")
    elif min(comparisons) >= 0:
        print("  No, the staffing rule improved at least one measure and matched or improved the other.")
    else:
        print("  It depends on the priority. Each rule did better on one measure.")

    print("  This checks which past setups each rule would shortlist. The archive "
          "records one setup per project, so the effect of reassigning staff is unknown.")


if __name__ == "__main__":
    main()
