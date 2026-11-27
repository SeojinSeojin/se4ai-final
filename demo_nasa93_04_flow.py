"""Replay NASA software proposals and check when budget estimates settle."""

from statistics import median, quantiles

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import project_label, read_projects


TARGETS = ("Effort", "Defects")
SEED = 25
AUDIT = 10
BATCH = 5
TOLERANCE = 0.10
CHECKS = 3


def estimates(history, proposals):
    for peers in similar_customers(history, proposals, ("Kloc",), 10):
        yield tuple(median(row[target] for row in peers) for target in TARGETS)


def main():
    projects = list(read_projects())
    start = AUDIT + SEED
    audit = [row for row in projects[:AUDIT] if row["Kloc"] is not None and row["Kloc"] > 0]
    history = [row for row in projects[AUDIT:start] if usable(row)]
    stream = projects[start:]
    bands = [quantiles([row[target] / row["Kloc"] for row in history], n=3)
             for target in TARGETS]

    print("Should Morgan approve, question, or reject each proposal?")
    print(f"This replay follows CSV order, starting with {len(history)} completed projects.")
    print("Each estimate is the median from up to 10 completed projects closest in code size.")
    print("Compare estimated staff-months and expected defects per thousand lines with")
    print("the lower and upper thirds of the starting history. Approve if both are in")
    print("the lower third, reject if both are in the upper third, and question otherwise.")
    print("These screening bands stand in for budget and quality limits.")
    print("The historical defect figures are themselves estimates.")
    print(f"  Approve bands: up to {bands[0][0]:.1f} staff-months and {bands[1][0]:.1f} defects.")
    print(f"  Reject bands: above {bands[0][1]:.1f} staff-months and {bands[1][1]:.1f} defects.")
    print("In this replay each project's recorded outcomes become available after its review.\n")

    previous = list(estimates(history, audit))
    stability = []
    for index, row in enumerate(stream, start=1):
        size = row["Kloc"]
        label = project_label(row)
        if size is None or size <= 0:
            print(f"  Project {label} | QUESTION | planned code size needed")
        else:
            (effort, defects), = estimates(history, [row])
            rates = (effort / size, defects / size)
            advice = "QUESTION"
            if all(rate <= low for rate, (low, _) in zip(rates, bands)):
                advice = "APPROVE"
            elif all(rate > high for rate, (_, high) in zip(rates, bands)):
                advice = "REJECT"
            print(f"  Project {label} | {advice:8} | {size:g} thousand lines"
                  f" | {effort:,.1f} staff-months | {defects:,.0f} expected defects")
        if usable(row):
            history.append(row)

        if index % BATCH == 0 or index == len(stream):
            current = list(estimates(history, audit))
            largest_change = max(
                abs(after - before) / max(abs(before), 1)
                for old, new in zip(previous, current)
                for before, after in zip(old, new)
            )
            stability.append((len(history), largest_change))
            previous = current

    print("\nHow many completed projects did it take for the estimates to settle?")
    print(f"We re-estimated the same {len(audit)} held-out proposals every {BATCH} arrivals")
    print(f"and at the end. Both estimates for every proposal must move by at most")
    print(f"{TOLERANCE:.0%} for {CHECKS} checks in a row, with a baseline of at least one unit.")
    streak = 0
    for count, change in stability:
        print(f"  {count:2} completed projects | largest estimate change {change:6.1%}")
        streak = streak + 1 if change <= TOLERANCE else 0
        if streak == CHECKS:
            steady_at = count
    if streak >= CHECKS:
        print(f"  Estimates met the rule at {steady_at} completed projects and stayed")
        print("  within the tolerance at each subsequent check in this replay.")
    else:
        print(f"  Estimates had not settled by the final check at {len(history)} completed projects.")


def usable(row):
    return (row["Kloc"] is not None and row["Kloc"] > 0
            and all(row[target] is not None for target in TARGETS))


if __name__ == "__main__":
    main()
