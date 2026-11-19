"""Compare effort estimates and staffing shortlists on held-out NASA projects."""

from math import isfinite, log
from random import Random
from statistics import mean, median

from demo_nasa93_02_guess import BUGS, DATA, EFFORT, SIZE, estimate, read_customers
from demo_nasa93_04_flow import LIMITS_PER_KLOC, classify, forecast
from demo_nasa93_05_blame import FACTORS, RATINGS


FOLDS = 5
PEOPLE = ("acap", "pcap")
LEVELS = {rating: rank for rank, rating in enumerate(RATINGS)}
TARGETS = (EFFORT, BUGS)
RATE_FIELDS = ("effort_rate", "defect_rate")
FEATURES = ("log_size", *FACTORS)


def projects():
    for _, row in read_customers(DATA):
        if not all(row[name] is not None and isfinite(row[name]) for name in (SIZE, *TARGETS)):
            continue
        if row[SIZE] <= 0 or row[EFFORT] <= 0 or row[BUGS] < 0:
            continue
        for name in FACTORS:
            row[name] = LEVELS.get((row[name] or "").strip())
        if any(row[name] is None for name in PEOPLE):
            continue
        row["log_size"] = log(row[SIZE])
        for target, rate in zip(TARGETS, RATE_FIELDS):
            row[rate] = row[target] / row[SIZE]
        yield row


def main():
    rows = list(projects())
    if len(rows) < FOLDS:
        print("Too few projects with usable outcomes and staffing ratings for either comparison.")
        return
    Random(42).shuffle(rows)
    folds = [rows[index::FOLDS] for index in range(FOLDS)]
    errors = {"Size × typical effort per 1,000 lines": [], "Closest projects by size": [],
              "Size and project ratings": []}
    advice, staffing = [], []
    for index, test in enumerate(folds):
        history = [row for number, fold in enumerate(folds) if number != index for row in fold]
        typical = median(row[RATE_FIELDS[0]] for row in history)
        scored = []
        for row in test:
            size = row[SIZE]
            rates = [estimate(history, row, FEATURES, rate) for rate in RATE_FIELDS]
            predictions = (size * typical, forecast(history, size)[0], size * rates[0])
            for values, prediction in zip(errors.values(), predictions):
                values.append(abs(prediction - row[EFFORT]))
            score = sum(rate / limit for rate, limit in zip(rates, LIMITS_PER_KLOC))
            scored.append((score, row))
        slots = max(1, len(test) // 4)
        advice.extend(row for _, row in sorted(scored, key=lambda item: item[0])[:slots])
        staffing.extend(sorted(test, key=lambda row: -sum(row[name] for name in PEOPLE))[:slots])

    print(f"Historical check on {len(rows)} projects in five groups. Each group was scored "
          "using only the other four. Recorded code size stands in for planned size.")
    print("\n1. Does the effort estimate beat code size alone?")
    print("The project estimate takes the average effort per 1,000 lines from up to 25 "
          "similar projects and scales it to the planned size. Similarity uses size and "
          "ratings such as complexity, reliability requirements, and team capability.")
    print("The proportional rule uses the median effort per 1,000 lines from past projects.")
    print("Average absolute miss in staff-months (lower is better)")
    for label, values in errors.items():
        print(f"  {label:<38} {mean(values):,.1f}")
    *baselines, model = map(mean, errors.values())
    for label, baseline in zip(errors, baselines):
        difference = baseline - model
        if difference == 0:
            print(f"  The project estimate tied the {label.lower()} rule.")
        else:
            direction = "less" if difference > 0 else "more"
            print(f"  The project estimate missed by {abs(difference):,.1f} staff-months "
                  f"{direction} on average than the {label.lower()} rule.")

    print("\n2. Is the advice better than always picking the top-rated people?")
    print("In each group, both rules shortlisted roughly one project in four. The staffing "
          "rule added analyst and programmer capability ratings, with ties broken by the "
          "initial shuffle. The advice ranked projects by predicted effort and defects, "
          "giving each equal weight relative to its planning limit.")
    effort_limit, defect_limit = LIMITS_PER_KLOC
    print(f"A project met both limits if it used at most {effort_limit:g} staff-months and "
          f"recorded at most {defect_limit:g} defects per 1,000 lines.")
    counts = []
    for label, selected in (("Project advice", advice), ("Highest-rated staff", staffing)):
        hits = sum(classify(row[SIZE], (row[EFFORT], row[BUGS])) == "Approve" for row in selected)
        counts.append(hits)
        effort, defects = (median(row[rate] for row in selected) for rate in RATE_FIELDS)
        print(f"  {label:<20} {hits}/{len(selected)} met both. Median per 1,000 lines "
              f"was {effort:.1f} staff-months and {defects:.1f} defects.")
    gap = counts[0] - counts[1]
    if gap:
        print(f"The advice shortlisted {abs(gap)} {'more' if gap > 0 else 'fewer'} "
              "projects that met both limits.")
    else:
        print("The rules shortlisted the same number of projects that met both limits.")
    print("This compares recorded projects with the teams they actually had. It cannot "
          "tell us what would happen if every project were assigned a top-rated team.")


if __name__ == "__main__":
    main()
