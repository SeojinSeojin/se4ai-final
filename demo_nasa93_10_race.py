"""Backtest effort estimates and compare two historical approval shortlists."""

from random import Random
from statistics import mean, median

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE, read_projects
from demo_nasa93_04_flow import LIMITS, OUTCOMES, estimate
from demo_nasa93_05_blame import RATINGS
from demo_nasa93_09_spot import PEERS, SIZE_FACTOR, valid

CONTEXT = ("rely", "cplx", "pmat", "acap", "pcap")
RATING_RANK = {rating: rank for rank, rating in enumerate(RATINGS)}


def top_staff(project):
    return project["acap"] == project["pcap"] == RATING_RANK["vh"]


def budget_score(outcomes):
    """Rank by the worse of the two fractions of the office's limits."""
    return max(value / limit for value, limit in zip(outcomes, LIMITS))


def main():
    projects = []
    for project in read_projects():
        if (valid(project[SIZE], 0) and valid(project[EFFORT], 0)
                and valid(project[DEFECTS], -1) and project[DEFECTS] >= 0):
            profile = {field: RATING_RANK.get(project[field]) for field in CONTEXT}
            projects.append({**project, **profile})

    top = [p for p in projects if top_staff(p)]
    others = [p for p in projects if not top_staff(p)]
    if len(top) < 2 or not others:
        print("Too few comparable records for the effort and staffing replay.")
        return

    Random(93).shuffle(others)
    folds = [[p, *others[i::len(top)]] for i, p in enumerate(top)]
    errors = []
    shortlists = {"Project-based advice": [], "Top-rated staff": []}
    for fold in folds:
        held_out = {p["idX"] for p in fold}
        history = [(p["idX"], p) for p in projects if p["idX"] not in held_out]
        find_peers = similar_customers(history, (SIZE, *CONTEXT), OUTCOMES)
        forecasts = {}
        for project in fold:
            peers = find_peers(project)[:PEERS]
            forecast = tuple(median(p[field] for _, p in peers) for field in OUTCOMES)
            forecasts[project["idX"]] = forecast
            size_only, _ = estimate(history, project[SIZE])
            actual = project[OUTCOMES[0]]
            errors.append((abs(size_only[0] - actual), abs(forecast[0] - actual)))

        reference = fold[0]
        size = reference[SIZE]
        candidates = [p for p in fold[1:] if size / SIZE_FACTOR <= p[SIZE] <= size * SIZE_FACTOR
                      and all(p[field] is not None for field in ("acap", "pcap"))]
        if not candidates:
            continue
        winner = min([reference, *candidates],
                     key=lambda p: (budget_score(forecasts[p["idX"]]), p["idX"]))
        shortlists["Project-based advice"].append(winner)
        shortlists["Top-rated staff"].append(reference)

    baseline, with_context = map(mean, zip(*errors))
    print("Does the effort estimate beat the size-only rule?")
    result = "Yes." if with_context < baseline else "No." if with_context > baseline else "It tied."
    print(f"{result} Across {len(errors)} held-out projects, the average absolute miss was "
          f"{with_context:,.1f} staff-months with project ratings and size, "
          f"versus {baseline:,.1f} with size alone.")
    print(f"Both estimates use the median of up to {PEERS} historical peers. "
          "The richer estimate also compares required reliability, product complexity, "
          "process maturity, and analyst and programmer capability.")
    print("Each estimate uses only projects outside its test group. Recorded size "
          "stands in for the size estimate available at sign-off.")

    print("\nIs the advice better than staffing every project with top-rated people?")
    print("This history cannot establish that. Only "
          f"{len(top)} projects had both very-high-rated analysts and programmers. "
          "Each project shows outcomes for the staffing it actually had.")
    compared = len(shortlists["Top-rated staff"])
    if not compared:
        print("No test group had a comparable alternative with known staffing ratings.")
        return
    print(f"As a historical approval check, both rules picked one proposal in each of "
          f"{compared} test groups with size-comparable alternatives. Alternatives had "
          f"between 1/{SIZE_FACTOR} and {SIZE_FACTOR} times the code size of the top-rated "
          "project. The advice picked the proposal with the lowest predicted use of "
          "its tighter limit, measured as a share of that limit.")
    print(f"We counted how many selections actually stayed within both example limits "
          f"of {LIMITS[0]:,} staff-months and {LIMITS[1]:,} recorded defects.")
    counts = []
    for label, selected in shortlists.items():
        outcomes = [tuple(p[field] for field in OUTCOMES) for p in selected]
        passed = sum(budget_score(actual) <= 1 for actual in outcomes)
        counts.append(passed)
        effort, defects = map(median, zip(*outcomes))
        print(f"  {label} — {passed}/{compared} within both limits. "
              f"Medians were {median(p[SIZE] for p in selected):g} thousand lines, "
              f"{effort:,.1f} staff-months, and {defects:,.0f} recorded defects.")

    difference = counts[0] - counts[1]
    if difference:
        direction = "more" if difference > 0 else "fewer"
        print(f"The advice found {abs(difference)} {direction} projects that met both limits "
              "in this shortlist check.")
    else:
        print("The shortlists tied on projects meeting both limits.")
    print("The shortlist result measures which recorded proposals each rule would flag "
          "as promising. The effect of changing staffing remains unknown.")


if __name__ == "__main__":
    main()
