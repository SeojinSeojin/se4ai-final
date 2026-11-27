"""Compare NASA93 effort forecasts and staffing rules on held-out projects."""

from math import log
from statistics import mean, median

from demo_marketing_02_guess import make_neighbor_finder
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_moot
from demo_nasa93_05_blame import RATINGS
from demo_nasa93_07_choose import rating
from demo_nasa93_08_fix import NEARBY, STEPS

PEOPLE = ("acap", "pcap", "pcon", "apex", "plex", "ltex")
TARGETS = ("effort_rate", "defect_rate")


def main():
    projects = []
    for record, row in enumerate(read_moot(DATA), start=1):
        if not row[SIZE] or row[SIZE] < 0 or row[EFFORT] is None:
            continue
        ratings = {key: STEPS.get(rating(row, key)) for key in RATINGS}
        projects.append(dict(
            row, **ratings, record=record, log_size=log(row[SIZE]),
            effort_rate=row[EFFORT] / row[SIZE],
            defect_rate=None if row[DEFECTS] is None else row[DEFECTS] / row[SIZE],
        ))

    errors = []
    staffing = []
    unsupported = 0
    for project in projects:
        history = [row for row in projects if row is not project]
        features = ("log_size", *(key for key in RATINGS
                                  if len({row[key] for row in history
                                          if row[key] is not None}) > 1))
        finders = [make_neighbor_finder(history, features, target) for target in TARGETS]

        def estimate(profile, find):
            rates = [rate for _, _, rate in find(profile)[:NEARBY]]
            return profile[SIZE] * median(rates)

        size_only = project[SIZE] * median(row["effort_rate"] for row in history)
        forecast = estimate(project, finders[0])
        errors.append((abs(forecast - project[EFFORT]),
                       abs(size_only - project[EFFORT])))

        bundles = {tuple(row[key] for key in PEOPLE) for row in history
                   if all(row[key] is not None for key in PEOPLE)}
        if not bundles or any(project[key] is None for key in PEOPLE):
            continue
        top = tuple(map(max, zip(*bundles)))
        unsupported += top not in bundles

        def outlook(bundle):
            profile = dict(project, **dict(zip(PEOPLE, bundle)))
            return tuple(estimate(profile, find) for find in finders)

        baseline = outlook(top)
        current = tuple(project[key] for key in PEOPLE)
        options = [outlook(bundle) for bundle in bundles
                   if all(new >= old for new, old in zip(bundle, current))]
        # Give both rules the same effort ceiling and allow the baseline as a fallback.
        advice = min((result for result in [baseline, *options] if result[0] <= baseline[0]),
                     key=lambda result: (result[1], result[0]))
        staffing.append((advice, baseline))

    model_error, baseline_error = map(mean, zip(*errors))
    print("Does our effort estimate beat the code-size-only rule?")
    print(f"{'Yes' if model_error < baseline_error else 'No'}. Across {len(errors)} projects, "
          f"the average miss was {model_error:,.1f} staff-months using similar projects "
          f"and {baseline_error:,.1f} using code size alone.")
    print(f"For each forecast, we set that project's outcomes aside. The size-only rule "
          f"uses the remaining projects' median staff-months per thousand lines. "
          f"The other forecast uses the median rate of the {NEARBY} closest projects "
          "by relative code size and planning ratings.")

    print("\nIs the staffing advice better than assigning top-rated people to every project?")
    if not staffing:
        print("The history has too few complete staffing profiles to compare the rules.")
        return
    advice, baseline = (tuple(map(mean, zip(*results))) for results in zip(*staffing))
    print("The model favors the tailored staffing rule."
          if any(tailored < top for tailored, top in zip(advice, baseline))
          else "The model shows no advantage for tailored staffing.")
    for label, (effort, defects) in (("Tailored staffing", advice), ("Top-rated staffing", baseline)):
        print(f"  {label} averages {effort:,.1f} projected staff-months "
              f"and {defects:,.0f} projected defects across {len(staffing)} projects.")
    print("Top-rated staffing takes the highest historical rating in each of six "
          "staff capability, continuity and experience categories. The tailored rule "
          "tries historical combinations that maintain or improve each current rating "
          "and chooses the fewest projected defects within the top-rated effort estimate, "
          "breaking ties on effort. It can fall back to the top-rated profile.")
    print(f"The combined top ratings were absent from the reference projects in "
          f"{unsupported} of {len(staffing)} comparisons. Both staffing outcomes are "
          "projections for the same projects at the same code size. The model both "
          "chooses and scores the tailored profiles, so the apparent savings need "
          "independent validation. The defect figures are expert estimates.")


if __name__ == "__main__":
    main()
