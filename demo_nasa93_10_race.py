"""Held-out effort forecast and matched historical staffing comparison."""

from math import exp, log
from pathlib import Path
from statistics import mean, median

import ezr


def power_curve(rows, size, outcome):
    """Fit outcome = a * size ** b on the log scale."""
    points = [(log(row[size]), log(row[outcome])) for row in rows
              if row[outcome] != "?"]
    x_mean = mean(x for x, _ in points)
    y_mean = mean(y for _, y in points)
    spread = sum((x - x_mean) ** 2 for x, _ in points)
    slope = (sum((x - x_mean) * (y - y_mean) for x, y in points)
             / spread if spread else 0)
    return lambda row: y_mean + slope * (log(row[size]) - x_mean)


def effort_race(table, size, effort):
    size_errors, adjusted_errors = [], []
    for held_out in table.rows:
        if held_out[effort] == "?":
            continue
        train = ezr.clone(table, [row for row in table.rows
                                  if row is not held_out and row[effort] != "?"])
        curve = power_curve(train.rows, size, effort)
        neighbors = sorted(train.rows,
                           key=lambda row: ezr.xdist(train, row, held_out))[:7]
        adjustment = median(log(row[effort]) - curve(row) for row in neighbors)
        size_errors.append(abs(exp(curve(held_out)) - held_out[effort]))
        adjusted_errors.append(
            abs(exp(curve(held_out) + adjustment) - held_out[effort]))
    baseline, adjusted = mean(size_errors), mean(adjusted_errors)
    print("Does the effort estimate beat code size alone?")
    print(f"  {'Yes' if adjusted < baseline else 'No'}, on these {len(size_errors)} "
          "held-out projects.")
    print(f"  Average absolute budget miss was {baseline:.1f} staff-months with "
          f"size alone and {adjusted:.1f} with the project ratings.")
    print("  Each forecast used a size curve fitted to the other projects. "
          "The ratings-based forecast also used the typical adjustment from "
          "the seven most similar projects.")


def staffing_race(table, size, outcomes):
    capability = [table.names.index(name) for name in ("acap", "pcap")]
    people = {"acap", "pcap", "pcon", "apex", "plex", "ltex"}
    context = ezr.Tbl([[name if name not in people else name + "X"
                        for name in table.names]])
    ratings = ("vl", "l", "n", "h", "vh", "xh")

    def team(row):
        return tuple(row[at] for at in capability)

    complete = [row for row in table.rows
                if all(value in ratings for value in team(row))
                and all(row[at] != "?" for at in outcomes)]
    top = tuple(max((row[at] for row in complete), key=ratings.index)
                for at in capability)
    top_rows = [row for row in complete if team(row) == top]
    other_rows = [row for row in complete if team(row) != top]
    summed_changes = [0.0 for _ in outcomes]
    used = set()
    pairs = switches = 0

    for top_row in top_rows:
        candidates = [row for row in other_rows if id(row) not in used
                      and 0.5 <= row[size] / top_row[size] <= 2]
        if len(top_rows) < 2 or not candidates:
            continue

        # Match on project context before fitting forecasts or scoring outcomes.
        match_context = ezr.clone(context, [row for row in complete
                                           if row is not top_row])
        alternative = min(candidates, key=lambda row: (
            ezr.xdist(match_context, row, top_row),
            abs(log(row[size] / top_row[size]))))
        used.add(id(alternative))
        pairs += 1
        train = ezr.clone(context, [row for row in complete
                                    if row is not top_row and row is not alternative])
        curves = [power_curve(train.rows, size, at) for at in outcomes]

        def score(profile):
            analogs = sorted((row for row in train.rows if team(row) == profile),
                             key=lambda row: ezr.xdist(train, row, top_row))[:3]
            if not analogs:
                return float("inf")
            # Equal weight to proportional changes in effort and defects.
            return sum(median(log(row[at]) - curve(row) for row in analogs)
                       for at, curve in zip(outcomes, curves))

        if score(team(alternative)) < score(top):
            switches += 1
            for i, at in enumerate(outcomes):
                # Compare at the top-rated project's size using the training curve.
                curve = curves[i]
                adjusted = alternative[at] * exp(curve(top_row) - curve(alternative))
                summed_changes[i] += adjusted - top_row[at]

    print("\nIs the staffing advice better than always assigning top-rated people?")
    print(f"  The file has {len(top_rows)} projects with the highest observed "
          f"analyst and programmer capability ratings ({top[0]}/{top[1]}).")
    if not pairs:
        print("  Too few comparable projects to run a historical staffing comparison.")
        return
    effort_change, defect_change = (change / pairs for change in summed_changes)
    print(f"  In {pairs} matched comparisons, the advice chose different staffing "
          f"{switches} times. Each comparison used forecasts trained without "
          "either project.")
    print("  The advice used similar past projects to rank the two staffing "
          "options, giving equal weight to proportional changes in effort and defects.")
    print(f"  Compared with always choosing the top-rated project, the advice "
          f"changed the averages by {effort_change:+.1f} staff-months and "
          f"{defect_change:+.1f} recorded defects after adjusting for size.")
    if effort_change <= 0 and defect_change <= 0 and (effort_change or defect_change):
        print("  The advice did better in this small historical check.")
    elif effort_change >= 0 and defect_change >= 0:
        print("  The advice showed no improvement in this historical check.")
    else:
        print("  The historical check showed a trade-off between effort and defects.")
    print("  Each pair used the closest available match on project ratings and size "
          "within a factor of two in size. These were different projects, so the comparison cannot "
          "establish what changing the staff would do on the same project.")


def main():
    source = Path(__file__).with_name("data") / "nasa93dem.csv"
    rows = ezr.csv(source)
    header = next(rows)
    size, effort, defects = (header.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    # Treat scope as a known input for both comparisons.
    header[size] = "Kloc"
    table = ezr.Tbl([header] + [row for row in rows if row[size] != "?"])
    effort_race(table, size, effort)
    staffing_race(table, size, (effort, defects))


if __name__ == "__main__":
    main()
