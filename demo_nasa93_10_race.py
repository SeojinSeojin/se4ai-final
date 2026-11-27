"""Backtest NASA effort estimates and compare two project staffing shortlists."""

from random import Random
from statistics import mean, median

from demo_marketing_01_remember import read_moot
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE
from demo_nasa93_04_flow import benchmarks, estimate
from demo_nasa93_08_fix import ORDER
from demo_nasa93_07_choose import rates


FOLDS = 5
STAFFING = ("acap", "pcap")


def compare(projects):
    size_errors, peer_errors = [], []
    advised, top_rated = [], []
    for fold in range(FOLDS):
        held_out = projects[fold::FOLDS]
        history = [row for i, row in enumerate(projects) if i % FOLDS != fold]
        size_rate = median(row[EFFORT] / row[SIZE] for row in history)
        (effort_rate, _), (defect_rate, _) = benchmarks(history)
        candidates = []
        for row in held_out:
            predicted = estimate(row, history)
            if predicted is None:
                continue
            size_errors.append(abs(row[EFFORT] - row[SIZE] * size_rate))
            effort, defects = predicted
            peer_errors.append(abs(row[EFFORT] - effort))
            if all(row[field] in ORDER for field in STAFFING):
                score = (effort / effort_rate + defects / defect_rate) / row[SIZE]
                staffing = sum(ORDER[row[field]] for field in STAFFING)
                candidates.append((score, staffing, row))

        slots = max(1, len(candidates) // 4)
        advised.extend(row for _, _, row in sorted(candidates, key=lambda item: item[0])[:slots])
        top_rated.extend(row for _, _, row in sorted(candidates, key=lambda item: -item[1])[:slots])
    return size_errors, peer_errors, advised, top_rated


def main():
    projects = [row for _, row in read_moot(DATA)
                if row[SIZE] is not None and row[SIZE] > 0
                and row[EFFORT] is not None and row[BUGS] is not None]
    for row in projects:
        row["cplx"] = (row["cplx"] or "").strip()
    Random(7).shuffle(projects)
    size_errors, peer_errors, advised, top_rated = compare(projects)

    print("NASA software budgeting backtest")
    print(f"Split {len(projects)} complete records into five groups. Each group is scored")
    print("using estimates based on the other four groups and recorded code size.")

    print("\nDoes the effort estimate beat using code size alone?")
    if peer_errors:
        baseline, model = mean(size_errors), mean(peer_errors)
        print(f"On the same {len(peer_errors)} projects, the average miss was "
              f"{baseline:,.1f} staff-months for size alone")
        print(f"and {model:,.1f} staff-months for the estimate using size and complexity.")
        if model == baseline:
            print("The two estimates tied on average.")
        else:
            result = "Yes" if model < baseline else "No"
            direction = "smaller" if model < baseline else "larger"
            print(f"{result}. Its average miss was "
                  f"{abs(model - baseline):,.1f} staff-months {direction}.")
    else:
        print("Too few comparable projects to measure an average miss.")
    print("Size alone uses the historical median staff-months per thousand lines.")
    print("The other estimate uses the median effort of up to five projects of similar")
    print("size and the same complexity, with at least three matches.")

    print("\nWould the advice beat staffing every project with top-rated people?")
    if advised:
        print(f"We can compare project shortlists. Each rule chose {len(advised)} projects")
        print("from the held-out groups, about a quarter of the eligible projects per group.")
        print("The advice favors low predicted effort and defects per thousand lines,")
        print("weighted equally relative to typical historical rates. The staffing rule")
        print("favors the highest combined analyst and programmer capability ratings.")
        print("Ties follow the shuffled project order.")
        advice_effort, advice_defects = rates(advised)
        top_effort, top_defects = rates(top_rated)
        for label, effort, defects in (
            ("Estimate-based advice", advice_effort, advice_defects),
            ("Top-rated staffing", top_effort, top_defects),
        ):
            print(f"  {label} | {effort:.2f} staff-months and {defects:.2f} defects")
        print("These are recorded medians per thousand lines of code.")
        if advice_effort <= top_effort and advice_defects <= top_defects and (
            advice_effort, advice_defects
        ) != (top_effort, top_defects):
            print("The advice had the better historical shortlist.")
        elif advice_effort >= top_effort and advice_defects >= top_defects and (
            advice_effort, advice_defects
        ) != (top_effort, top_defects):
            print("Top-rated staffing had the better historical shortlist.")
        elif (advice_effort, advice_defects) == (top_effort, top_defects):
            print("The shortlists tied on both measures.")
        else:
            print("Each shortlist did better on one measure.")
    print("Whether assigning top-rated people to every project would work better")
    print("remains unknown. The archive records one staffing setup per project.")


if __name__ == "__main__":
    main()
