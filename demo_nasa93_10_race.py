"""Compare NASA93 effort forecasts and staffing rules on historical projects."""

from heapq import nsmallest
from math import log
from statistics import mean, median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_customers
from demo_nasa93_04_flow import complete, estimates
from demo_nasa93_05_blame import LABELS, RATINGS


OUTCOMES = EFFORT, DEFECTS
STAFF = "acap", "pcap"
TOP = "vh", "vh"
CONTEXT = tuple(field for field in LABELS if field not in STAFF)


def staffing(row):
    return tuple(row[field] for field in STAFF)


def distance(project, peer, fields):
    ratings = [peer[field] != project[field] for field in fields
               if project[field] is not None]
    return abs(log(peer[SIZE] / project[SIZE])) + mean(ratings or [0])


def forecast(project, history, fields):
    peers = nsmallest(10, history, key=lambda peer: distance(project, peer, fields))
    return tuple(median(peer[field] for peer in peers) for field in OUTCOMES)


def effort_race(rows):
    print("1. Does the estimate beat using code size alone?")
    errors = [], []
    for i, project in enumerate(rows):
        history = rows[:i] + rows[i + 1:]
        size_only, _ = estimates(project[SIZE], history)
        with_ratings, _ = forecast(project, history, LABELS)
        for bucket, prediction in zip(errors, (size_only, with_ratings)):
            bucket.append(abs(project[EFFORT] - prediction))

    baseline, proposed = map(mean, errors)
    print(f"Estimated each of {len(rows)} projects from the other projects, using delivered "
          "code size as a stand-in for the planning estimate.")
    print("Both methods take the median staff time of ten similar projects. The second "
          "also matches on project and team ratings.")
    print(f"Average miss in staff-months\n  Size alone {baseline:,.1f}\n"
          f"  Size and ratings {proposed:,.1f}")
    verdict = ("Yes, adding the ratings reduced the average miss." if proposed < baseline else
               "No, adding the ratings increased the average miss." if proposed > baseline else
               "The two estimates tied.")
    print(verdict)


def staffing_race(rows):
    print("\n2. Is the staffing advice better than always using top-rated people?")
    groups = {}
    for project in rows:
        setup = staffing(project)
        if all(rating in RATINGS for rating in setup):
            groups.setdefault(setup, []).append(project)

    # Hold out one project per staffing option before consulting any outcomes.
    pairs = []
    for top in groups.get(TOP, []):
        peers = {}
        for setup, group in groups.items():
            if setup == TOP or len(group) < 3:
                continue
            comparable = [peer for peer in group if 0.5 <= peer[SIZE] / top[SIZE] <= 2]
            if comparable:
                peers[setup] = min(comparable, key=lambda peer: distance(top, peer, CONTEXT))
        top_history = [row for row in groups[TOP] if row is not top]
        if not peers or len(top_history) < 2:
            continue
        estimates_by_setup = {TOP: forecast(top, top_history, CONTEXT)}
        for setup, peer in peers.items():
            history = [row for row in groups[setup] if row is not peer]
            estimates_by_setup[setup] = forecast(top, history, CONTEXT)

        budget, quality = estimates_by_setup[TOP]
        # Seek fewer defects while keeping predicted effort within the top team's estimate.
        choice = min((setup for setup, (effort, _) in estimates_by_setup.items()
                      if effort <= budget),
                     key=lambda setup: (estimates_by_setup[setup][1], setup != TOP))
        pairs.append((top, peers.get(choice, top)))

    print("Top-rated means very high ratings for both analysts and programmers. "
          f"Only {len(groups.get(TOP, []))} projects had both.")
    print("For each such project, compare staffing options using other projects. "
          "Recommend a switch if it predicts fewer defects within the top team's estimated effort.")
    print("Check switches against a held-out project with the recommended staffing, "
          "similar project ratings, and half to twice the code size. Compare actual "
          "staff-months and defects per thousand lines to account for size differences.")
    switches = [(top, peer) for top, peer in pairs if peer is not top]
    print(f"Recommended switching in {len(switches)} of {len(pairs)} comparisons "
          "with eligible alternatives.")
    if not switches:
        print("No evidence of an improvement over always using top-rated staff.")
        return

    wins = 0
    for top, peer in switches:
        baseline = [top[field] / top[SIZE] for field in OUTCOMES]
        advised = [peer[field] / peer[SIZE] for field in OUTCOMES]
        wins += advised[0] <= baseline[0] and advised[1] < baseline[1]
        print(f"  Staff-months {baseline[0]:.2f} to {advised[0]:.2f}, "
              f"defects {baseline[1]:.2f} to {advised[1]:.2f} per thousand lines.")
    print(f"{wins} of {len(switches)} switches had fewer defects without more staff time "
          "per thousand lines.")
    print(f"The switches used {len({id(peer) for _, peer in switches})} distinct "
          "comparison projects. Project differences can also affect these outcomes.")
    if wins == 0:
        print("No, the staffing advice showed no improvement in this comparison.")
    print("These few historical comparisons are insufficient to establish that the advice "
          "beats the top-rated staffing rule on new projects.")


def main():
    rows = [row for _, row in read_customers(DATA) if complete(row)]
    if len(rows) < 2:
        print("Too few completed projects to compare estimates or staffing rules.")
        return
    effort_race(rows)
    staffing_race(rows)


if __name__ == "__main__":
    main()
