"""Explain an effort estimate and support a budget decision with NASA93 cases."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RATINGS = {
    "prec": "familiarity with this kind of project",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size relative to code size",
    "cplx": "software complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution-time constraints",
    "stor": "memory constraints",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development support",
    "sced": "schedule pressure rating",
}
LEVEL = dict(vl="very low", l="low", n="nominal", h="high",
             vh="very high", xh="extra high")
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"


def load_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        return [
            {
                name: None if (value := cell.strip()) == "?"
                else float(value) if name[0].isupper() else value
                for name, cell in raw.items()
            }
            for raw in reader
        ]


class EffortModel:
    """Ridge regression on log effort, with one indicator per observed rating."""

    def __init__(self, history, fields):
        self.fields = fields
        self.typical_size = median(row[SIZE] for row in history)
        modes = {field: Counter(row[field] for row in history if row[field] is not None)
                 for field in fields}
        self.typical = {field: counts.most_common(1)[0][0]
                        for field, counts in modes.items()}
        self.levels = [(field, value) for field, counts in modes.items()
                       for value in sorted(counts) if value != self.typical[field]]

        columns = list(zip(*(self.features(row) for row in history)))
        averages = [mean(column) for column in columns]
        centered = [[value - average for value in column]
                    for column, average in zip(columns, averages)]
        logs = [math.log(row[EFFORT]) for row in history]
        average_log = mean(logs)
        residuals = [value - average_log for value in logs]
        self.weights = [0.0] * len(columns)
        # Coordinate descent with a small penalty to stabilize rare ratings.
        denominators = [sum(value ** 2 for value in column) + 2 for column in centered]
        for _ in range(500):
            largest_change = 0
            for j, column in enumerate(centered):
                old = self.weights[j]
                gradient = sum(value * residual for value, residual in zip(column, residuals))
                change = (gradient - 2 * old) / denominators[j]
                self.weights[j] += change
                residuals = [residual - change * value
                             for value, residual in zip(column, residuals)]
                largest_change = max(largest_change, abs(change))
            if largest_change < 1e-9:
                break
        self.baseline = average_log - sum(a * w for a, w in zip(averages, self.weights))

    def features(self, row):
        return [math.log(row[SIZE] / self.typical_size)] + [
            float(row[field] == value) for field, value in self.levels
        ]

    def explain(self, row):
        effects = [x * w for x, w in zip(self.features(row), self.weights)]
        ratings = [(field, value, effect)
                   for (field, value), effect in zip(self.levels, effects[1:]) if effect]
        return math.exp(self.baseline + sum(effects)), effects[0], ratings


def neighbors(proposal, history, fields):
    size_span = math.log(max(row[SIZE] for row in history) /
                         min(row[SIZE] for row in history))

    def compare(row):
        known = [field for field in fields
                 if proposal[field] is not None and row[field] is not None]
        matches = sum(proposal[field] == row[field] for field in known)
        rating_gap = 1 - matches / len(known) if known else 1
        size_gap = min(1, abs(math.log(proposal[SIZE] / row[SIZE])) / size_span)
        return (size_gap + rating_gap) / 2, matches, len(known), row

    return sorted(map(compare, history), key=lambda item: (item[0], -item[2]))[:5]


def main():
    projects = load_projects()
    # Use a fold with a rejection example and keep repeated IDs together.
    demo_fold = 4
    history = [row for row in projects if int(row["idX"]) % 5 != demo_fold
               and all(row[key] is not None and row[key] > 0 for key in (SIZE, EFFORT))
               and row[DEFECTS] is not None]
    proposals = [row for row in projects if int(row["idX"]) % 5 == demo_fold and row[SIZE] is not None
                 and row[SIZE] > 0]
    fields = [field for field in RATINGS
              if len({row[field] for row in history if row[field] is not None}) > 1]
    model = EffortModel(history, fields)
    effort_limit = quantiles([row[EFFORT] for row in history], method="inclusive")[2]
    defect_limit = quantiles([row[DEFECTS] for row in history], method="inclusive")[2]
    examples = []
    for proposal in proposals:
        estimate, size_effect, rating_effects = model.explain(proposal)
        cases = neighbors(proposal, history, fields)
        over_both = sum(row[EFFORT] > effort_limit and row[DEFECTS] > defect_limit
                        for _, _, _, row in cases)
        if estimate > effort_limit and over_both >= 3:
            examples.append((proposal, estimate, size_effect, rating_effects, cases, over_both))

    print("NASA93 budget review")
    print(f"Used {len(history)} past projects and held out {len(proposals)} as proposals.")
    print("For this demo, the historical 75th percentiles set the review cutoffs.")
    print(f"Those cutoffs are {effort_limit:,.1f} staff-months and {defect_limit:,.0f} defects.")
    print("The demo recommends rejection when estimated effort exceeds its cutoff and "
          "at least three of the five closest past projects exceeded both cutoffs.")
    if not examples:
        print("No held-out proposal meets the demo rejection rule.")
        return

    # Choose the qualifying example with the closest set of historical cases.
    proposal, estimate, size_effect, ratings, cases, over_both = min(
        examples, key=lambda example: mean(case[0] for case in example[4])
    )
    print(f"Showing held-out project {proposal['idX']}, the qualifying proposal with the closest cases.")

    baseline = math.exp(model.baseline)
    print("\nWhy we expect high effort")
    print(f"We estimate about {estimate:,.0f} staff-months for this proposal.")
    print(f"The model estimates {baseline:,.0f} staff-months at the historical median size "
          f"({model.typical_size:g} thousand lines) with the most common ratings.")
    print(f"At {proposal[SIZE]:g} thousand lines, size alone changes that estimate "
          f"to {baseline * math.exp(size_effect):,.0f} staff-months.")
    net_rating_change = math.expm1(sum(effect for _, _, effect in ratings))
    direction = "raise" if net_rating_change >= 0 else "lower"
    print(f"Taken together, the proposal ratings {direction} the size-only estimate "
          f"by {abs(net_rating_change):.0%}.")
    print("The largest rating effects, compared with the most common historical ratings, are")
    for field, value, effect in sorted(ratings, key=lambda item: -abs(item[2]))[:3]:
        direction = "higher" if effect > 0 else "lower"
        print(f"  {RATINGS[field].capitalize()} is {LEVEL[value]} versus "
              f"{LEVEL[model.typical[field]]}, making the estimate "
              f"{abs(math.expm1(effect)):.0%} {direction} with other inputs held fixed.")
    print("These effects combine multiplicatively and reflect patterns in the historical data.")

    print("\nWhy we recommend rejecting the proposal as submitted")
    print(f"The effort estimate exceeds the review cutoff, and {over_both} of the five "
          "closest past projects exceeded both cutoffs.")
    print("We ranked past projects by code size and agreement on ratings, "
          "giving size and the rating profile equal weight.")
    print(f"{'Project':>8} {'Year':>6} {'K lines':>9} {'Ratings matched':>16} "
          f"{'Staff-months':>13} {'Defects':>9} {'Above both':>11}")
    for _, matches, known, row in cases:
        above = row[EFFORT] > effort_limit and row[DEFECTS] > defect_limit
        print(f"{row['idX']:>8} {row['YearX']:>6.0f} {row[SIZE]:>9g} "
              f"{f'{matches}/{known}':>16} {row[EFFORT]:>13,.1f} "
              f"{row[DEFECTS]:>9,.0f} {'yes' if above else 'no':>11}")
    if proposal[EFFORT] is not None and proposal[DEFECTS] is not None:
        print(f"For comparison, the held-out project actually recorded {proposal[EFFORT]:,.1f} "
              f"staff-months and {proposal[DEFECTS]:,.0f} defects.")


if __name__ == "__main__":
    main()
