import random
from statistics import median as med

from lib import col, nasa_vectors, neighbors, percentile, read_csv, NASA_COLS_SUBSET, dist

header, rows = read_csv("./data/nasa93dem.csv")

ASK_A = "Find the team and process setup with the best results, while digging up as few old project files as possible."
ASK_B = "For a new flight project where failure is not an option, which setup gives the fewest defects without blowing the budget?"

KLOC, EFFORT, DEFECTS, IDS, RELY = "Kloc+", "Effort-",  "Defects-", "idX", "rely"
SETUP_COLS = ["acap", "pcap", "apex", "plex", "ltex", "tool", "pmat"]

STARTING_FILES = 5
FILES_BUDGET = 25

def best_rate_found(rate, setups, budget, seed=123):
    all_projects = list(range(len(rate)))
    random.Random(seed).shuffle(all_projects)

    opened = all_projects[:STARTING_FILES]
    unopened = all_projects[STARTING_FILES:]

    while len(opened) < budget:
        best_so_far = min(opened, key=lambda p: rate[p])
        unopened.sort(key=lambda p: dist(setups[p], setups[best_so_far]))
        opened.append(unopened.pop(0))
    return min(rate[p] for p in opened)

def flight_setup(rate, defects_per_kloc, reliability, ids):
    high_reliability = [x for x in range(len(ids)) if reliability[x] == "vh"]
    budget_cap = med(rate[x] for x in high_reliability)
    affordable = [x for x in high_reliability if rate[x] <= budget_cap]

    winner = min(affordable, key=lambda p: rate[p])
    winner_setup = {c: col(header, rows, c)[winner] for c in SETUP_COLS}
    print(f" project {ids[winner]}: {defects_per_kloc[winner]:.1f} defects/KLOC, {rate[winner]:.1f} staff-months/KLOC\n setup {winner_setup}")


def main():
    kloc, effort, defects, ids, reliability = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, DEFECTS),
        col(header, rows, IDS),
        col(header, rows, RELY),
    )
    rate = [e / k for k, e in zip(kloc, effort)]
    defects = [d / k for k, d in zip(kloc, defects)]
    setups = nasa_vectors(header, rows, SETUP_COLS)

    secret_true_best = min(rate)

    print(ASK_A)
    found = best_rate_found(rate, setups, FILES_BUDGET)
    print(f" after {FILES_BUDGET} of 93 files opened, best found: {found:.2f} staff-months/KLOC")
    best_project = rate.index(secret_true_best)
    print(f" true best is {secret_true_best:.2f} (project {ids[best_project]})")

    print()
    print(ASK_B)
    flight_setup(rate, defects, reliability, ids)
        


if __name__ == "__main__":
    main()
