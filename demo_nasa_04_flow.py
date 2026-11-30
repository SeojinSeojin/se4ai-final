from statistics import median as med

from lib import col, read_csv, steady

header, rows = read_csv("./data/nasa93dem.csv")
KLOC, EFFORT, YEAR = "Kloc+", "Effort-", "YearX"
ASK_A = "As each new proposal arrives, tell me right away whether to approve, question, or reject it."
ASK_B = (
    "Tell me when you've seen enough past projects that your estimates stop changing."
)
NO_IDEA_YET_THRESHOLD = 5


def proposals(kloc, effort, order):
    seen = []
    approve, unsure, reject = 0, 0, 0
    prev = None
    checks = []

    for n, i in enumerate(order, 1):
        if len(seen) >= NO_IDEA_YET_THRESHOLD:
            ratio = effort[i] / (med(seen) * kloc[i])
            if ratio < 1.5:
                approve += 1
            elif ratio < 3:
                unsure += 1
            else:
                reject += 1
        seen.append(effort[i] / kloc[i])
        cur = med(seen)
        if prev:
            checks.append((n, abs(cur - prev) / prev))
        prev = cur

    print(ASK_A)
    print("The following is based on Staff-month/KLOC ratios:")
    print(f"Approve: {approve}, Unsure: {unsure}, Reject: {reject}")
    print()
    print(ASK_B)
    print(f"Estimates stopped changing after {steady(checks)} projects")


def main():
    kloc, effort, year = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, YEAR),
    )
    order = sorted(range(len(kloc)), key=lambda i: year[i])
    proposals(kloc, effort, order)


if __name__ == "__main__":
    main()
