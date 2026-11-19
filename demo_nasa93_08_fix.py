"""Find small changes to example NASA93 project profiles at fixed scope."""

from itertools import combinations, product
from pathlib import Path
from statistics import median, quantiles

import ezr


RATINGS = ("vl", "l", "n", "h", "vh", "xh")
ACTION_NAMES = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}
RATING_NAMES = dict(zip(
    RATINGS, ("very low", "low", "nominal", "high", "very high", "extra high")
))


def predict(table, profile, peers, outcome):
    """Use the median outcome of the seven closest profiles, including ties."""
    distances = sorted(
        ((ezr.xdist(table, profile, peer), peer) for peer in peers),
        key=lambda pair: pair[0],
    )
    cutoff = distances[6][0]
    return median(outcome(peer) for distance, peer in distances if distance <= cutoff)


def changes(table, profile, peers):
    """Try one or two rating upgrades jointly seen in at least three peers."""
    options = []
    for col in table.x:
        current = profile[col.at]
        if col.txt not in ACTION_NAMES or current not in RATINGS:
            continue
        start = RATINGS.index(current)
        upgrades = [
            (col, rating, step - start)
            for step, rating in enumerate(RATINGS)
            if step > start and sum(peer[col.at] == rating for peer in peers) >= 3
        ]
        if upgrades:
            options.append(upgrades)

    for count in (1, 2):
        for groups in combinations(options, count):
            for edits in product(*groups):
                if sum(all(peer[col.at] == rating for col, rating, _ in edits)
                       for peer in peers) < 3:
                    continue
                revised = profile.copy()
                for col, rating, _ in edits:
                    revised[col.at] = rating
                yield edits, revised


def find_example(table, rows, size, outcome, target, quality=False):
    examples = []
    for profile in rows:
        peers = sorted(
            (peer for peer in rows if peer is not profile),
            key=lambda peer: abs(peer[size] - profile[size]),
        )[:30]
        limit = target([outcome(peer) for peer in peers])
        before = predict(table, profile, peers, outcome)
        if before > limit > 0:
            examples.append((before / limit, profile, peers, before, limit))

    # Start with the largest estimated gap and choose an example with a feasible fix.
    for _, profile, peers, before, limit in sorted(
        examples, key=lambda example: example[0], reverse=True
    ):
        feasible = []
        for edits, revised in changes(table, profile, peers):
            after = predict(table, revised, peers, outcome)
            if after <= limit:
                steps = sum(step for _, _, step in edits)
                cost = (steps, len(edits)) if quality else (len(edits), steps)
                feasible.append((cost, after, edits))
        if feasible:
            _, after, edits = min(
                feasible, key=lambda fix: (*fix[0], fix[1])
            )
            return profile, before, limit, after, edits
    return None


def report(table, example, heading, unit, target_name):
    print(f"\n{heading}")
    if example is None:
        print("No example reached this target within the rating upgrades tested.")
        return
    profile, before, limit, after, edits = example
    size = profile[table.names.index("Kloc+")]
    project = profile[table.names.index("idX")]
    print(f"Historical project {project} is the stand-in ({size:g} thousand lines of code).")
    print(f"Current estimate is {before:,.2f} {unit}. "
          f"The {target_name} is {limit:,.2f} {unit}.")
    for col, rating, steps in edits:
        step_label = "step" if steps == 1 else "steps"
        print(f"Raise {ACTION_NAMES[col.txt]} from {RATING_NAMES[profile[col.at]]} "
              f"to {RATING_NAMES[rating]} ({steps} rating {step_label}).")
    print(f"With this plan, the estimate is {after:,.2f} {unit}.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = (table.names.index(name) for name in
                             ("Kloc+", "Effort-", "Defects-"))
    rows = [row for row in table.rows
            if all(row[at] != "?" for at in (size, effort, defects)) and row[size] > 0]

    print("NASA93 budget and quality examples")
    print("Each estimate uses the closest seven project profiles (plus ties) among "
          "the 30 other projects nearest in code size. Scope stays fixed.")
    print("Examples are selected from projects whose estimates miss their targets "
          "and can reach them with one or two rating upgrades seen in the records.")
    budget = find_example(table, rows, size, lambda row: row[effort], median)
    report(table, budget, "Smallest change to meet the budget", "staff-months",
           "example budget (median for similar-sized projects)")
    quality = find_example(
        table, rows, size, lambda row: row[defects] / row[size],
        lambda rates: quantiles(rates, n=4, method="inclusive")[0], quality=True,
    )
    report(table, quality, "Cheapest change to match the best teams",
           "defects per thousand lines",
           "quality target (cutoff for the best quarter of similar-sized projects)")
    print("\nFor budget, fewest ratings changed wins, then fewest rating steps. "
          "For quality, each rating step counts equally toward cost because "
          "the records contain no prices for upgrades.")
    print("These estimates reflect historical associations. "
          "Actual effort and defect counts may differ.")


if __name__ == "__main__":
    main()
