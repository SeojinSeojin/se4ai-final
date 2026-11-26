"""Explain an effort estimate and a proposal screening decision from NASA93."""
import csv
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
EFFORT = "Effort-"
DEFECTS = "Defects-"
NEIGHBOR_COUNT = 5
LABELS = {
    "pmat": "development process maturity",
    "rely": "required software reliability",
    "data": "database size",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "sced": "required development schedule",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = []
        for raw in reader:
            project = {}
            for name, field in raw.items():
                value = field.strip()
                if value == "?":
                    project[name] = None
                elif name[0].isupper():
                    project[name] = float(value)
                else:
                    project[name] = value
            rows.append(project)
        return rows, [name for name in reader.fieldnames
                      if not name.endswith(("+", "-", "X"))]


def fit_inputs(history, inputs):
    """Drop constant inputs and record numeric ranges from the archive."""
    ranges = {}
    for name in inputs:
        values = {row[name] for row in history if row[name] is not None}
        if len(values) > 1:
            ranges[name] = max(values) - min(values) if name[0].isupper() else None
    return ranges


def nearest(proposal, history, ranges, omit=None):
    def distance(project):
        gaps = []
        for name, span in ranges.items():
            if name == omit:
                continue
            left, right = proposal[name], project[name]
            if left is None or right is None:
                gaps.append(1.0)
            elif span is None:
                gaps.append(float(left != right))
            else:
                gaps.append(min(1.0, abs(left - right) / span))
        return sum(gaps) / len(gaps) if gaps else 0.0

    ranked = sorted(((distance(row), row) for row in history), key=lambda match: match[0])
    cutoff = ranked[min(NEIGHBOR_COUNT, len(ranked)) - 1][0]
    return [match for match in ranked if match[0] <= cutoff]


def estimate(matches, outcome):
    return median(project[outcome] for _, project in matches)


def main():
    projects, inputs = read_projects()
    # Replay a historical profile as a proposal, hiding its recorded outcomes.
    proposal_row = next(row for row in projects if row["idX"] == "79")
    proposal = {name: proposal_row[name] for name in inputs}
    history = [row for row in projects if row is not proposal_row
               and row[EFFORT] is not None and row[DEFECTS] is not None]
    ranges = fit_inputs(history, inputs)
    matches = nearest(proposal, history, ranges)
    effort = estimate(matches, EFFORT)
    defects = estimate(matches, DEFECTS)
    effort_limit, defect_limit = (
        quantiles([row[outcome] for row in history], n=4, method="inclusive")[2]
        for outcome in (EFFORT, DEFECTS)
    )
    exceeded = [
        label for value, limit, label in (
            (effort, effort_limit, "effort"), (defects, defect_limit, "defect count")
        ) if value > limit
    ]

    print("NASA93 software budget review")
    print(f"Practice proposal based on project {proposal_row['idX']}'s planning ratings.")
    print("Its entire record is held out of the comparison archive. Matching uses project ratings only.")
    print()
    print("1. Why does this proposal look expensive?")
    print(f"Estimated effort is {effort:,.1f} staff-months, the median of the closest "
          f"past projects. The archive median is {median(row[EFFORT] for row in history):,.1f}.")
    sensitivity = []
    for name in ranges:
        without_rating = estimate(nearest(proposal, history, ranges, omit=name), EFFORT)
        sensitivity.append((effort - without_rating, name, without_rating))
    upward = sorted((item for item in sensitivity if item[0] > 0), reverse=True)
    for drop, name, revised in upward[:3]:
        rating = RATINGS.get(proposal[name], proposal[name])
        print(f"  The proposal's {LABELS.get(name, name)} rating is {rating}. "
              f"Ignoring that rating when choosing comparable projects lowers the "
              f"estimate to {revised:,.1f} staff-months (down {drop:,.1f}).")
    if not upward:
        print("  No single rating raised the estimate in this check. "
              "The high estimate comes from the outcomes of the projects matched on the full profile.")
    print("These comparisons explain how the estimate was formed. Each change comes from "
          "choosing a different set of past projects.")
    print()
    print("2. Should Morgan reject the proposal as submitted?")
    print("Recommendation — " + ("reject as submitted." if exceeded else
                                  "keep under review."))
    print(f"Comparable-project medians are {effort:,.1f} staff-months and {defects:,.0f} defects.")
    print(f"This demo recommends rejection when either estimate exceeds its archive "
          f"75th-percentile thresholds of {effort_limit:,.1f} staff-months and "
          f"{defect_limit:,.0f} defects.")
    if exceeded:
        print(f"Threshold exceeded for {' and '.join(exceeded)}.")
    print(f"Closest past projects (at least {NEIGHBOR_COUNT}, including ties). "
          "Rating difference is the share of varying ratings that differ or are missing.")
    print(f"{'Project':>7} {'Center':>7} {'Year':>6} {'Rating difference':>18} "
          f"{'Staff-months':>14} {'Defects':>10}")
    for distance, project in matches:
        print(f"{project['idX']:>7} {project['centerX']:>7} {project['YearX']:>6.0f} "
              f"{distance:>17.1%} {project[EFFORT]:>14,.1f} {project[DEFECTS]:>10,.0f}")


if __name__ == "__main__":
    main()
