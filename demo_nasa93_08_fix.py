"""Search historical NASA93 profiles for small, budget-aware planning changes."""

from statistics import median, quantiles

from demo_marketing_02_guess import make_neighbor_finder
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_moot
from demo_nasa93_05_blame import LEVELS, RATINGS
from demo_nasa93_07_choose import BUDGET_MULTIPLIER, rating

EDITABLE = ("pmat", "acap", "pcap", "apex", "plex", "ltex", "tool")
STEPS = {level: step for step, level in enumerate(LEVELS)}
NEARBY = 5


def settings(row):
    return tuple(row[key] for key in EDITABLE)


def changes(row, bundle):
    return [(key, row[key], level) for key, level in zip(EDITABLE, bundle)
            if row[key] != level]


def smallest_fix(row, bundles, estimate, qualifies):
    candidates = []
    for bundle in bundles:
        edits = changes(row, bundle)
        if not edits or any(old > new for _, old, new in edits):
            continue
        outlook = estimate(dict(row, **dict(zip(EDITABLE, bundle))))
        if qualifies(outlook):
            steps = sum(new - old for _, old, new in edits)
            candidates.append((steps, len(edits), *outlook, bundle))
    if candidates:
        return min(candidates)


def report(row, before, fix, effort_ceiling):
    size = row[SIZE]
    effort, defects = before
    print(f"Example project record {row['record']} plans for {size:g} thousand lines of code.")
    print(f"The effort ceiling for this search is {effort_ceiling * size:,.1f} staff-months.")
    print(f"Current estimate is {effort * size:,.1f} staff-months and "
          f"{defects:.1f} estimated defects per thousand lines.")
    steps, _, effort, defects, bundle = fix
    labels = tuple(LEVELS.values())
    print(f"Smallest qualifying change ({steps} rating {'step' if steps == 1 else 'steps'})")
    for key, old, new in changes(row, bundle):
        print(f"- Raise {RATINGS[key]} from {labels[old]} to {labels[new]}.")
    print(f"With those settings, plan for {effort * size:,.1f} staff-months and "
          f"{defects:.1f} estimated defects per thousand lines.")


def main():
    projects = []
    for record, row in enumerate(read_moot(DATA), start=1):
        if row[SIZE] is None or row[SIZE] <= 0 or any(
            row[key] is None for key in (EFFORT, DEFECTS)
        ):
            continue
        ratings = {key: STEPS.get(rating(row, key)) for key in RATINGS}
        if any(ratings[key] is None for key in EDITABLE):
            continue
        projects.append(dict(row, **ratings, record=record,
                             effort_rate=row[EFFORT] / row[SIZE],
                             defect_rate=row[DEFECTS] / row[SIZE]))

    # Reserve every fifth data row for examples and keep its outcomes out of the model.
    history = [row for row in projects if row["record"] % 5]
    examples = [row for row in projects if row["record"] % 5 == 0]
    bundles = {settings(row) for row in history}
    features = (SIZE, *(key for key in RATINGS if len({row[key] for row in history}) > 1))
    finders = [make_neighbor_finder(history, features, key)
               for key in ("effort_rate", "defect_rate")]

    def estimate(row):
        return tuple(median(value for _, _, value in find(row)[:NEARBY]) for find in finders)

    budget = BUDGET_MULTIPLIER * median(row["effort_rate"] for row in history)
    best, _, high = quantiles([row["defect_rate"] for row in history], method="inclusive")
    scored = [(row, estimate(row)) for row in examples]
    print("No live proposal, team history, or approved budget was supplied. "
          "We use held-out NASA93 projects as examples and median rates from the five "
          "most similar training projects by size and project ratings to estimate "
          "effort and defects. For each question we show the first eligible example "
          "with a qualifying change.")
    print("The search holds scope and requirements fixed and tries previously recorded "
          "combinations of process maturity, staff skills and experience, and tool support. "
          "Each step up the rating scale counts equally. Ties favor fewer changes, "
          "then lower estimated effort and defects.")

    for question, explanation, eligible, qualifies, limit in (
        ("What is the smallest change that brings the proposal within budget?",
         f"The trial ceiling is {budget:.2f} staff-months per thousand lines "
         f"({BUDGET_MULTIPLIER:.0%} of the historical median). Estimated defect density "
         "must stay at or below its current estimate.",
         lambda row, before: before[0] > budget,
         lambda after, before: after[0] <= budget and after[1] <= before[1],
         lambda before: budget),
        ("What is the cheapest change that brings the team in line with our best?",
         f"The best quarter of historical projects had at most {best:.1f} estimated "
         "defects per thousand lines. Estimated effort must stay at or below its current estimate.",
         lambda row, before: row["defect_rate"] >= high and before[1] > best,
         lambda after, before: after[1] <= best and after[0] <= before[0],
         lambda before: before[0]),
    ):
        print(f"\n{question}\n{explanation}")
        skipped = []
        for row, before in scored:
            if eligible(row, before):
                fix = smallest_fix(row, bundles, estimate, lambda after: qualifies(after, before))
                if fix is not None:
                    report(row, before, fix, limit(before))
                    break
                skipped.append(str(row["record"]))
        else:
            print("No eligible example had a qualifying change." if skipped else
                  "No held-out example meets the starting criteria.")
        if skipped:
            print("The historical options fell short for earlier eligible records "
                  + ", ".join(skipped) + ".")

    print("\nRating steps stand in for implementation cost. The file provides expert "
          "defect estimates and historical comparisons. Actual costs, shipped bugs, "
          "and the effect of making these changes remain uncertain.")


if __name__ == "__main__":
    main()
