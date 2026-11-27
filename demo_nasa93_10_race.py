"""Replay effort estimates and staffing choices on NASA93 projects."""

from math import log1p
from statistics import mean, median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_02_guess import estimate
from demo_nasa93_05_blame import FACTORS
from demo_nasa93_08_fix import LEVEL, profile

STAFF = ("acap", "pcap")
CONTEXT = tuple(field for field in FACTORS if field not in STAFF)
OUTCOMES = (EFFORT, DEFECTS)


def distance(row, peer, fields):
    return (4 * abs(log1p(row[SIZE]) - log1p(peer[SIZE]))
            + sum(abs(a - b) for a, b in zip(profile(row, fields), profile(peer, fields))))


def rates(row):
    return tuple(row[outcome] / row[SIZE] for outcome in OUTCOMES)


def compare_effort(projects):
    print("Does the effort estimate beat using code size alone?")
    errors = []
    for row in projects:
        history = [peer for peer in projects if peer is not row]
        size_only = median(estimate(history, row[SIZE], EFFORT))
        closest = sorted(history, key=lambda peer: distance(row, peer, FACTORS))[:5]
        with_ratings = median(peer[EFFORT] for peer in closest)
        errors.append((abs(size_only - row[EFFORT]), abs(with_ratings - row[EFFORT])))

    baseline, model = map(mean, zip(*errors))
    answer = "Yes." if model < baseline else "No." if model > baseline else "They tied."
    print(f"{answer} Across {len(errors)} projects, the average miss was "
          f"{baseline:,.1f} staff-months with size alone and "
          f"{model:,.1f} with size and project ratings. Lower is better.")
    print("Each estimate used the middle effort of the five closest other projects. "
          "We left the project being estimated out of both methods.")


def compare_staffing(projects):
    print("\nIs the advice better than always assigning top-rated people?")
    top = [row for row in projects if profile(row, STAFF) == (LEVEL["vh"],) * 2]
    others = [row for row in projects if row not in top]
    results = []
    for best in top:
        if not others:
            break
        alternative = min(others, key=lambda peer: distance(best, peer, CONTEXT))
        others.remove(alternative)
        history = [row for row in projects if row is not best and row is not alternative]
        benchmarks = tuple(map(median, zip(*(rates(row) for row in history))))

        def forecast(option):
            proposed = dict(best, **{field: option[field] for field in STAFF})
            closest = sorted(history, key=lambda peer: distance(proposed, peer, FACTORS))[:5]
            predicted = map(median, zip(*(rates(peer) for peer in closest)))
            return sum(rate / (benchmark or 1) for rate, benchmark in zip(predicted, benchmarks))

        choice = min((best, alternative), key=forecast)
        results.append((rates(best), rates(choice), choice is alternative))

    if not results:
        print("The archive has too few projects to compare the two staffing choices.")
        return

    effort_top, defects_top = map(mean, zip(*(best for best, _, _ in results)))
    effort_advice, defects_advice = map(mean, zip(*(choice for _, choice, _ in results)))
    gaps = (effort_advice - effort_top, defects_advice - defects_top)
    if all(gap == 0 for gap in gaps):
        answer = "The two policies tied on both measures in this replay."
    elif max(gaps) <= 0:
        answer = "Yes in this replay. The advice improved at least one measure."
    elif min(gaps) >= 0:
        answer = "No. Always choosing top-rated staff did better in this replay."
    else:
        answer = "The replay showed a trade-off between effort and defects."
    switches = sum(changed for _, _, changed in results)
    print(answer)
    print(f"We matched {len(results)} projects with very-high-rated analysts and programmers "
          "to separate projects with similar size and other ratings.")
    print("The advice compared the two staffing options at the top-rated project's size "
          "and other ratings, using five similar projects outside the pair for each forecast. "
          "It gave effort and defects equal weight relative to their typical historical rates.")
    print(f"It chose the alternative staffing in {switches} of {len(results)} pairs. "
          "The recorded outcomes averaged, per 1,000 lines of code:")
    print(f"  Always top-rated     {effort_top:.2f} staff-months and {defects_top:.2f} defects")
    print(f"  Choose using advice  {effort_advice:.2f} staff-months and {defects_advice:.2f} defects")
    print("The pairs come from different historical projects. This small replay cannot "
          "establish what would happen if Morgan changed staffing on the same project.")


def main():
    projects = [
        row for _, row in load_customers(DATA)
        if row[SIZE] is not None and row[SIZE] > 0
        and all(row[outcome] is not None for outcome in OUTCOMES)
        and all((row[field] or "").strip() in LEVEL for field in FACTORS)
    ]
    if len(projects) < 7:
        print("Too few complete projects to compare effort estimates and staffing advice.")
        return
    compare_effort(projects)
    compare_staffing(projects)


if __name__ == "__main__":
    main()
