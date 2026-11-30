from statistics import median as med

from lib import col, read_csv

header, rows = read_csv("./data/nasa93dem.csv")
KLOC, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
BANDS = [("Small", 0, 25), ("Medium", 25, 100), ("Large", 100, float("inf"))]
ASK_A = "A new project has just been proposed. How many staff-months should I budget for it?"
ASK_B = "How many defects should QA expect from that project, so I know how many testers to assign?"

TABLE_HEADER = f"{'Band':>6s} {'Projects':>9s} {'Effort':>10s} {'Defects':>10s}"


def get_table(kloc, effort, defects):
    table = []
    for name, lo, hi in BANDS:
        idx = [i for i, k in enumerate(kloc) if lo <= k < hi]
        med_effort = med(effort[i] for i in idx)
        med_defect = med(defects[i] for i in idx)
        table.append((name, len(idx), med_effort, med_defect))
    return table


def show_table(table):
    print(TABLE_HEADER)
    for name, n, med_effort, med_defect in table:
        print(f"{name:>6s} {n:9d} {med_effort:10.0f} {med_defect:10.0f}")


def main():
    kloc, effort, defects = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, DEFECTS),
    )

    print(ASK_A)
    print(ASK_B)
    print()
    print("Sizes in KLOC: 0-25 (small), 25-100 (medium), 100+ (large)")
    print("Effort and defect values are medians.")
    print("Use approximate project size to estimate effort and defects.\n")

    table = get_table(kloc, effort, defects)
    show_table(table)


if __name__ == "__main__":
    main()
