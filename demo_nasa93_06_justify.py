"""Explain a NASA proposal screen using earlier projects and their outcomes."""

from statistics import mean, median

import ezr
from demo_marketing_02_guess import NEIGHBORS, nearest
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_04_flow import OUTCOMES, decision
from demo_nasa93_05_blame import DRIVER_LABELS


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    project_id, year, size, effort_at, defects_at = map(
        table.names.index, ("idX", "YearX", "Kloc+", *OUTCOMES)
    )
    features = tuple(col.txt for col in table.x)
    complete = sorted(
        (row for row in table.rows if "?" not in (row[year], row[effort_at], row[defects_at])),
        key=lambda row: row[year],
    )
    for proposal in complete[NEIGHBORS:]:
        history = [row for row in complete if row[year] < proposal[year]]
        if len(history) < NEIGHBORS:
            continue
        effort_limit, defect_limit = (
            median(row[at] for row in history[:NEIGHBORS]) for at in (effort_at, defects_at)
        )
        training, matches = nearest(table.names, history, proposal, features, OUTCOMES)
        averages = ezr.mids(ezr.clone(training, matches))
        effort, defects = (averages[col.at] for col in training.y)
        if decision(effort, defects, effort_limit, defect_limit) == "Reject":
            break
    else:
        print("No proposal met the rejection rule with enough earlier projects for comparison.")
        return

    peers = [history[match[-1]] for match in matches]
    print(f"NASA proposal screen for Morgan | Project {proposal[project_id]} ({proposal[year]})")
    print(f"This historical replay averages {len(peers)} projects from earlier years with")
    print("the closest planning ratings. Each known proposal rating gets equal weight.")
    print("Screening limits are the medians of the first "
          f"{NEIGHBORS} complete projects by year.")
    print("The screen recommends rejection when both estimates exceed their limits.")

    print("\nWhy does this proposal look expensive?")
    print(f"  Similar projects averaged {effort:,.1f} staff-months, "
          f"{effort - effort_limit:,.1f} above the {effort_limit:,.1f} screening limit.")
    contrasts = []
    for col in table.x:
        rating = proposal[col.at]
        if rating == "?":
            continue
        same, other = [], []
        for row in peers:
            if row[col.at] != "?":
                (same if row[col.at] == rating else other).append(row[effort_at])
        if min(len(same), len(other)) >= 5 and mean(same) > mean(other):
            contrasts.append((mean(same) - mean(other), col.txt, rating, same, other))
    for _, name, rating, same, other in sorted(contrasts, reverse=True)[:3]:
        print(f"  The proposal's {DRIVER_LABELS[name]} rating is {RATINGS.get(rating, rating)}.")
        print(f"    Peers with that rating averaged {mean(same):,.1f} staff-months "
              f"({len(same)} projects), compared with {mean(other):,.1f} "
              f"({len(other)} projects) at other ratings.")
    print("  These comparisons use total effort. Code volume and other ratings may")
    print("  also explain the differences.")

    print("\nWhy reject, and how did the closest past projects turn out?")
    print(f"  Screen recommendation: Reject. The effort estimate exceeds its limit,")
    print(f"  and the estimate of {defects:,.1f} recorded defects exceeds the "
          f"{defect_limit:,.1f} defect limit.")
    print("  The five closest matches, in order, with their recorded outcomes")
    print(f"  {'Project':>7} {'Year':>6} {'1,000 lines of code':>20} "
          f"{'Staff-months':>14} {'Defects':>10}")
    for row in peers[:5]:
        volume = "unknown" if row[size] == "?" else f"{row[size]:,.1f}"
        print(f"  {row[project_id]:>7} {row[year]:>6} {volume:>20} "
              f"{row[effort_at]:>14,.1f} {row[defects_at]:>10,}")


if __name__ == "__main__":
    main()
