"""Find small, historically supported changes for two example NASA projects."""

from pathlib import Path
from statistics import median, quantiles

import ezr


# These are planning levers. Project constraints and delivered size stay fixed.
LEVERS = {
    "resl": "resolve risks early (architecture and risk resolution)",
    "team": "improve team cohesion",
    "docu": "adjust documentation to fit project needs",
    "tool": "adjust software tool support",
    "site": "adjust site and communication support",
    "sced": "change the required development schedule",
}
RATINGS = {"vl": "very low", "l": "low", "n": "nominal",
           "h": "high", "vh": "very high", "xh": "extra high"}


def estimate(table, profile, peers, outcome):
    """Use the median outcome of the five closest peer profiles."""
    closest = sorted(peers, key=lambda row: ezr.xdist(table, profile, row))[:5]
    return median(map(outcome, closest))


def fixes(table, profile, peers, outcome, target):
    """Compare individual rating changes and bundles observed in size peers."""
    levers = [col for col in table.x if col.txt in LEVERS and profile[col.at] != "?"]
    original = tuple(profile[col.at] for col in levers)
    bundles = {tuple(row[col.at] for col in levers) for row in peers}
    for i, col in enumerate(levers):
        for value in {row[col.at] for row in peers} - {"?", original[i]}:
            bundles.add(original[:i] + (value,) + original[i + 1:])

    feasible = []
    for bundle in sorted(bundles):
        changes = [(col, value) for col, old, value in zip(levers, original, bundle)
                   if old != value]
        if not changes or any(value == "?" for _, value in changes):
            continue
        # Require at least five analogues with the proposed ratings.
        support = [row for row in peers
                   if all(row[col.at] == value for col, value in changes)]
        if len(support) < 5:
            continue
        revised = profile.copy()
        for col, value in changes:
            revised[col.at] = value
        predicted = estimate(table, revised, support, outcome)
        if predicted <= target:
            feasible.append((len(changes), predicted, bundle, changes, len(support)))
    return min(feasible, default=None)


def report(history, profile, title, outcome, target_fraction, unit):
    table = ezr.clone(history, [row for row in history.rows if row is not profile])
    size = history.names.index("Kloc+")
    peers = sorted((row for row in table.rows if row[size] != "?" and
                    outcome(row) is not None),
                   key=lambda row: abs(row[size] - profile[size]))[:25]
    values = [outcome(row) for row in peers]
    target = (median(values) if target_fraction == 0.5
              else quantiles(values, n=4, method="inclusive")[0])
    baseline = estimate(table, profile, peers, outcome)
    print(f"\n{title} (example project {profile[0]}, {profile[size]:g} thousand lines)")
    print(f"  Baseline estimate: {baseline:,.1f} {unit}. Target: {target:,.1f}.")
    if baseline <= target:
        print("  The estimate already meets the target. No change is needed.")
        return
    result = fixes(table, profile, peers, outcome, target)
    if result is None:
        print("  No tested change with enough historical support meets the target.")
        return
    count, predicted, _, changes, support = result
    print(f"  Smallest supported change ({count} rating{'s' if count != 1 else ''}):")
    for col, value in changes:
        old = RATINGS.get(profile[col.at], profile[col.at])
        if col.txt == "sced" and (profile[col.at], value) == ("l", "n"):
            print("    Replace the compressed development schedule with a standard schedule.")
        else:
            print(f"    {LEVERS[col.txt].capitalize()} from {old} to {RATINGS.get(value, value)}.")
    print(f"  Revised estimate: {predicted:,.1f} {unit}, down {baseline - predicted:,.1f}.")
    print(f"  {support} of the 25 size peers had the proposed ratings.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    history = ezr.Tbl(ezr.csv(str(path)))
    effort = history.names.index("Effort-")
    defects = history.names.index("Defects-")
    size = history.names.index("Kloc+")

    def defect_rate(row):
        if row[defects] != "?" and row[size] != "?" and row[size] > 0:
            return row[defects] / row[size]
        return None

    print("NASA software planning examples")
    print("The budget proxy is the median effort among the 25 closest projects by size.")
    print("The quality target is the best quartile of defects per thousand lines among size peers.")
    print("Estimates use five similar historical projects, excluding the example itself.")
    print("The search tests single changes and combinations seen in the historical projects.")
    print("Revised estimates use five projects that had the proposed ratings.")
    print("Each rating change counts equally because the data has no implementation prices.")
    print("These comparisons show historical associations. Actual savings and defect reduction need validation.")
    # These illustrative cases were selected to show a supported change for each ask.
    projects = {row[0]: row for row in history.rows}
    report(history, projects[56], "Bring the proposal in line with budget",
           lambda row: None if row[effort] == "?" else row[effort], 0.5, "staff-months")
    report(history, projects[76], "Bring the team in line with the best teams",
           defect_rate, 0.25, "defects per thousand lines")


if __name__ == "__main__":
    main()
