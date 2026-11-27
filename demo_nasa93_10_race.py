"""Compare NASA software estimates and planning advice with simple rules."""

from random import Random
from statistics import mean, median

from demo_marketing_01_remember import percentile
from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import read_projects
from demo_nasa93_04_flow import estimates, usable
from demo_nasa93_07_choose import per_kloc
from demo_nasa93_08_fix import RANK

STAFF = ("acap", "pcap", "apex", "plex", "ltex")


def staffing_score(row):
    return mean(row[name] for name in STAFF)


def staffing_replay(history, test, peers):
    reference = [sorted(rates) for rates in zip(*map(per_kloc, history))]

    def risk(matches):
        rates = map(median, zip(*map(per_kloc, matches)))
        return mean(percentile(rate, ordered) for rate, ordered in zip(rates, reference))

    budget = max(1, len(test) // 4)
    advised = sorted(zip(test, peers), key=lambda pair: (risk(pair[1]), pair[0]["record"]))
    top_staff = sorted(test, key=lambda row: (-staffing_score(row), row["record"]))
    return [row for row, _ in advised[:budget]], top_staff[:budget]


def main():
    projects = [row for row in read_projects() if usable(row)]
    if len(projects) < 5:
        print("Too few complete projects to compare effort estimates or staffing advice.")
        return

    ratings = tuple(name for name in projects[0] if any(
        isinstance(row[name], str) and row[name].strip() in RANK for row in projects
    ))
    projects = [dict(row, **{name: RANK.get((row[name] or "").strip()) for name in ratings})
                for row in projects]
    Random(42).shuffle(projects)
    size_errors, advice_errors = [], []
    advised, top_staff = [], []

    for fold in range(5):
        history = [row for i, row in enumerate(projects) if i % 5 != fold]
        test = projects[fold::5]
        peers = list(similar_customers(history, test, ("Kloc", *ratings), 10))
        for row, (size_only, _), matches in zip(test, estimates(history, test), peers):
            size_errors.append(abs(row["Effort"] - size_only))
            advice_errors.append(abs(row["Effort"] - median(peer["Effort"] for peer in matches)))

        staffed_test = [(row, matches) for row, matches in zip(test, peers)
                        if all(row.get(name) is not None for name in STAFF)]
        if staffed_test:
            candidates, matches = zip(*staffed_test)
            picked, baseline = staffing_replay(history, candidates, matches)
            advised.extend(picked)
            top_staff.extend(baseline)

    size_error, advice_error = mean(size_errors), mean(advice_errors)
    answer = ("Yes" if advice_error < size_error else
              "No, the errors tied" if advice_error == size_error else "No")
    print(f"Checked {len(projects)} historical projects in five groups. Each group's")
    print("estimates used only the other groups. The archive gives delivered code size.")
    print("\nDoes our effort estimate beat code size alone?")
    print(f"  {answer}. Average miss from recorded effort")
    print(f"    Code size alone          {size_error:,.1f} staff-months")
    print(f"    Code size plus ratings   {advice_error:,.1f} staff-months")
    print("  Both rules take the median effort of up to 10 similar projects.")

    print("\nIs the advice better than choosing the highest-rated staff?")
    if not advised:
        print("  Too few projects have the staffing ratings needed for this comparison.")
        return

    print(f"  In each test group, both rules shortlisted about a quarter of projects")
    print(f"  ({len(advised)} picks per rule in total). Our advice weighs predicted effort")
    print("  and expected bug rates equally by rank. The staffing rule averages")
    print("  analyst and programmer capability and three experience ratings.")
    print("  CSV order breaks ties. Outcomes below are averages per thousand lines.")
    results = []
    for label, rows in (("Our shortlist", advised), ("Highest staffing ratings", top_staff)):
        effort, defects = map(mean, zip(*map(per_kloc, rows)))
        results.append((effort, defects))
        print(f"    {label:24} {effort:,.1f} staff-months, {defects:,.1f} expected bugs")
    for label, first, second in zip(("effort", "expected bugs"), *results):
        direction = "lower" if first < second else "higher" if first > second else "the same"
        print(f"  Our shortlist had {direction} {label} per thousand lines.")
    print("  This replay compares existing project plans. The archive has one staffing")
    print("  setup per project, so it cannot tell us what reassigning staff would change.")
    print("  The archive's bug counts are estimates.")


if __name__ == "__main__":
    main()
