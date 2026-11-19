"""Replay NASA93 proposals and measure how estimates change with more history."""

from pathlib import Path
from statistics import median, quantiles

import ezr


MIN_HISTORY = 10
NEIGHBORS = 5
AUDIT_SIZE = 20
CHECKPOINT_STEP = 10
TOLERANCES = {"Kloc+": 1, "Effort-": 1, "Defects-": 10}


def proposal(history, project):
    """Expose only proposal inputs to the estimator."""
    inputs = ["?"] * len(history.names)
    for col in history.x:
        inputs[col.at] = project[col.at]
    return inputs


def estimate(history, inputs):
    prediction = inputs.copy()
    for col in history.y:
        prediction[col.at] = "?"
    if all(inputs[col.at] == "?" for col in history.x):
        return None

    neighbors = sorted(history.rows, key=lambda row: ezr.xdist(history, inputs, row))
    for col in history.y:
        observed = [row[col.at] for row in neighbors if row[col.at] != "?"]
        if len(observed) < NEIGHBORS:
            return None
        prediction[col.at] = median(observed[:NEIGHBORS])
    return prediction


def decision(history, inputs):
    if len(history.rows) < MIN_HISTORY:
        return "QUESTION", None, "too few completed projects"
    prediction = estimate(history, inputs)
    if prediction is None:
        return "QUESTION", None, "insufficient inputs or outcome history"

    scores = [
        ezr.ydist(history, row)
        for row in history.rows
        if all(row[col.at] != "?" for col in history.y)
    ]
    if len(scores) < MIN_HISTORY:
        return "QUESTION", prediction, "too few complete outcomes for comparison"

    favorable, unfavorable = quantiles(scores, n=3, method="inclusive")
    score = ezr.ydist(history, prediction)
    if score < favorable:
        return "APPROVE", prediction, "more favorable than most past projects"
    if score > unfavorable:
        return "REJECT", prediction, "less favorable than most past projects"
    return "QUESTION", prediction, "within the middle range of past projects"


def replay(header, projects):
    print("Proposal decisions")
    print("Projects arrive in recorded year order, with file order breaking ties.")
    print("The replay reveals each project's results before the next proposal arrives.")
    print("Estimates use the median outcomes of the five closest past projects")
    print("with a known outcome for each measure. Only proposal inputs find matches.")
    print("The best and worst historical thirds set the approval and rejection cutoffs.")
    print("The score gives equal weight to more delivered code, less effort, and fewer defects.")
    print()

    history = ezr.Tbl([header])
    project_id = header.index("idX")
    size, effort, defects = (header.index(name) for name in TOLERANCES)
    for project in projects:
        action, prediction, reason = decision(history, proposal(history, project))
        details = ""
        if prediction is not None:
            details = (
                f" | Estimated {prediction[size]:,.1f} thousand lines, "
                f"{prediction[effort]:,.1f} staff-months, "
                f"{prediction[defects]:,.0f} defects"
            )
        print(f"Project {project[project_id]:>2}  {action:<8}  {reason}{details}")
        ezr.addRow(history, project)


def within_tolerance(goals, previous, current):
    if previous is None or current is None:
        return False
    return all(
        abs(current[col.at] - previous[col.at])
        <= max(TOLERANCES[col.txt], 0.10 * abs(previous[col.at]))
        for col in goals
    )


def report_stability(header, projects):
    print("\nWhen do estimates settle?")
    print(f"Keep the latest {AUDIT_SIZE} proposals fixed and use only their inputs.")
    print("A checkpoint passes when at least 90% of these proposals have all three")
    print("estimates within 10% of the previous checkpoint, with minimum tolerances")
    print("of 1 thousand lines, 1 staff-month, and 10 defects.")
    print("Require two consecutive passes and no later failures in this replay.")

    training, audit = projects[:-AUDIT_SIZE], projects[-AUDIT_SIZE:]
    history = ezr.Tbl([header])
    inputs = [proposal(history, row) for row in audit]
    previous = None
    passing_counts = []
    for count, row in enumerate(training, start=1):
        ezr.addRow(history, row)
        if count % CHECKPOINT_STEP and count != len(training):
            continue
        current = [estimate(history, row) for row in inputs]
        if previous is not None:
            stable = sum(
                within_tolerance(history.y, before, after)
                for before, after in zip(previous, current)
            )
            passes = stable / len(audit) >= 0.90
            print(f"  {count:>2} completed projects | {stable:>2}/{len(audit)} stable"
                  f" | {'pass' if passes else 'fail'}")
            if passes:
                passing_counts.append(count)
            else:
                passing_counts.clear()
        previous = current

    if len(passing_counts) >= 2:
        print(f"Estimates met the stability rule at {passing_counts[1]} completed projects.")
    else:
        print(f"Stability was not confirmed with {len(training)} completed projects.")
    print("This measures changes in estimates as history grows. Accuracy requires actual outcomes.")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    rows = ezr.csv(str(path))
    header = next(rows)
    year = header.index("YearX")
    projects = sorted(rows, key=lambda row: row[year])
    replay(header, projects)
    report_stability(header, projects)


if __name__ == "__main__":
    main()
