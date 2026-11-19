"""Explain a NASA software budget estimate and show the closest precedents."""

from heapq import nsmallest
from statistics import mean, median, quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS, fit, guess
from demo_nasa93_05_blame import LABELS, LEVELS


TARGETS = ("Effort-", "Defects-")
EXAMPLE_ID = 77


def main():
    projects = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    project_id, size, effort, defects = map(
        projects.names.index, ("idX", "Kloc+", *TARGETS)
    )
    example = next(row for row in projects.rows if row[project_id] == EXAMPLE_ID)
    history = [row for row in projects.rows if row is not example]
    features = [col.txt for col in projects.x]
    model = fit(projects.names, history, features, TARGETS)
    profile = [example[col.at] for col in projects.x]
    estimate, expected_defects = guess(model, profile)
    nearby = nsmallest(NEIGHBORS, model.rows, key=lambda row: ezr.xdist(model, profile, row))
    effort_at = model.names.index("Effort-")
    nearby_efforts = [row[effort_at] for row in nearby if row[effort_at] != "?"]
    original = {id(row): source for row, source in zip(model.rows, history)}
    efforts, defect_counts = (
        [row[at] for row in history if row[at] != "?"] for at in (effort, defects)
    )
    effort_limit = quantiles(efforts, method="inclusive")[2]
    defect_limit = quantiles(defect_counts, method="inclusive")[2]

    print("Why do we expect this proposal to be expensive?")
    print(f"  This example borrows the planning ratings from project {EXAMPLE_ID} and")
    print("  leaves that project's results out of the comparison.")
    print(f"  Budget about {estimate:,.0f} staff-months. The {len(nearby)} closest past")
    print(f"  projects averaged that much, compared with {mean(efforts):,.0f} across the archive.")
    print(f"  Comparable projects had a median of {median(nearby_efforts):,.0f} staff-months")
    print(f"  and ranged from {min(nearby_efforts):,.0f} to {max(nearby_efforts):,.0f}.")
    print("  We match on planning ratings, counting each rating equally. Delivered")
    print("  code size, effort and defects are historical results shown for context.")
    print("  Two requirements that help explain which projects we compared:")
    for feature in ("rely", "cplx"):
        at = model.names.index(feature)
        rating = profile[at]
        matches = sum(row[at] == rating for row in nearby)
        print(f"    {LEVELS[rating].capitalize()} {LABELS[feature]} "
              f"({matches} of {len(nearby)} comparable projects shared this rating).")
    print("  Reliability requirements can add verification work, and complex software")
    print("  can take more work to design and test. The estimate comes from the recorded")
    print("  effort of similar projects. Planned code size is unknown.")

    print("\nShould we approve this proposal as submitted?")
    print("  For this example, reject if both forecasts exceed the levels that mark")
    print("  the highest quarter of historical effort and defect counts.")
    print(f"  Effort forecast {estimate:,.0f} staff-months | cutoff {effort_limit:,.0f}")
    print(f"  Defect forecast {expected_defects:,.0f} defects | cutoff {defect_limit:,.0f}")
    if estimate > effort_limit and expected_defects > defect_limit:
        print("  Recommendation: Reject as submitted. Both forecasts exceed the cutoffs.")
    else:
        print("  Recommendation: This screening rule does not call for rejection.")

    print("\n  The five closest past projects, in order of similarity")
    print(f"  {'Project ID':>10}  {'Matching ratings':>16}  {'1,000 lines':>11}  "
          f"{'Staff-months':>12}  {'Defects':>9}")
    for row in nearby[:5]:
        source = original[id(row)]
        matches = sum(profile[col.at] != "?" and profile[col.at] == row[col.at]
                      for col in model.x)
        outcomes = ["unknown" if source[at] == "?" else f"{source[at]:,g}"
                    for at in (size, effort, defects)]
        print(f"  {source[project_id]:>10}  {f'{matches}/{len(features)}':>16}  "
              f"{outcomes[0]:>11}  {outcomes[1]:>12}  {outcomes[2]:>9}")


if __name__ == "__main__":
    main()
