"""Replay the NASA effort forecast and staffing shortlist on recorded projects."""

from statistics import mean

import ezr
from demo_marketing_02_guess import NEIGHBORS, estimate
from demo_nasa93_01_remember import DATA
from demo_nasa93_04_flow import OUTCOMES
from demo_nasa93_05_blame import effort_ratios, rates


RATE_GOALS = ("EffortRate-", "DefectRate-")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    effort_at, analyst, programmer = map(
        table.names.index, (OUTCOMES[0], "acap", "pcap")
    )
    bugs = {row[0]: rate for row, _, rate in rates(table, "Defects-")}
    size_only = {row[0]: row[effort_at] / ratio for row, ratio in effort_ratios(table)}
    projects = [(row, size, effort_rate) for row, size, effort_rate in rates(table, "Effort-")
                if row[0] in bugs and row[0] in size_only]
    names = (*table.names, *RATE_GOALS)
    features = ("Kloc", *(col.txt for col in table.x))
    records = [(*row, effort_rate, bugs[row[0]]) for row, _, effort_rate in projects]

    baseline_errors, advice_errors, ranked = [], [], []
    for i, (row, size, _) in enumerate(projects):
        history = records[:i] + records[i + 1:]
        predicted, _ = estimate(names, history, row, features, RATE_GOALS)
        baseline_errors.append(abs(size_only[row[0]] - row[effort_at]))
        advice_errors.append(abs(predicted[0] * size - row[effort_at]))

        # Rank by distance from low effort and low defects, with equal weight.
        scale = ezr.Tbl([list(RATE_GOALS), *(peer[-2:] for peer in history)])
        ranked.append((ezr.ydist(scale, predicted), records[i]))

    baseline, advice = mean(baseline_errors), mean(advice_errors)
    print("Does our effort estimate beat the code-size rule?")
    print(f"  Each of {len(projects)} projects was forecast using other projects only.")
    print(f"  Both forecasts multiply code size by the average effort rate of up to {NEIGHBORS}")
    print("  peers. The rule picks peers by code size. Our estimate also uses planning ratings.")
    print(f"  Average miss from actual effort: {baseline:,.1f} staff-months using size alone")
    print(f"  and {advice:,.1f} staff-months using size and ratings.")
    verdict = "Yes" if advice < baseline else "No" if advice > baseline else "They tied"
    print(f"  {verdict} on average forecast error in this archive.")

    eligible = [(score, row) for score, row in ranked
                if "?" not in (row[analyst], row[programmer])]
    top_staff = [row for _, row in eligible if row[analyst] == row[programmer] == "vh"]
    print("\nIs our advice better than always using top-rated people?")
    if not top_staff:
        print("  The archive has no projects with both staffing ratings at the top level.")
        return
    shortlist = [row for _, row in sorted(eligible, key=lambda item: item[0])[:len(top_staff)]]
    print(f"  This historical shortlist compares {len(top_staff)} projects per rule.")
    print("  The staffing rule takes projects rated very high for both analysts and programmers.")
    print("  Our advice takes the lowest combined forecast for effort and defects per")
    print("  1,000 lines, giving both measures equal weight after scaling on the other projects.")
    print("  The recorded averages per 1,000 lines were:")
    results = []
    for label, group in (("Our advice", shortlist), ("Top-rated staff", top_staff)):
        effort, defects = (mean(row[at] for row in group) for at in (-2, -1))
        results.append((effort, defects))
        print(f"    {label}: {effort:.2f} staff-months and {defects:.2f} defects")
    for unit, actual, benchmark in zip(("staff-months", "defects"), *results):
        direction = "fewer" if actual < benchmark else "more" if actual > benchmark else "the same"
        print(f"  Our shortlist recorded {direction} {unit} per 1,000 lines.")
    print("  The archive can compare recorded setups. Estimating the effect of assigning")
    print("  different people to the same project would require additional evidence.")


if __name__ == "__main__":
    main()
