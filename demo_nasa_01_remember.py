from lib import col, norm, read_csv, mean
from statistics import median as med

header, rows = read_csv("./data/nasa93dem.csv")
KLOC, EFFORT, DEFECTS, IDX, RELY = "Kloc+", "Effort-", "Defects-", "idX", "rely"

ASK_A = "Which of our 93 past projects delivered the most software for the least effort and fewest bugs?"
ASK_B = "Group our past projects into a handful of types I can name and budget for differently."
NAMES = {"l": "low-stakes", "n": "normal", "h": "high", "vh": "very-high"}


def top_projects(productivity, density, kloc, effort, defects, ids, top=5):
    print(ASK_A)
    score = [(p + (1 - d)) / 2 for p, d in zip(norm(productivity), norm(density))]
    best = sorted(range(len(score)), key=lambda i: score[i], reverse=True)[:top]
    print(
        f"{'Project':>8s} {'Score':>8s} {'KLOC':>8s} {'Effort':>15s} {'Productivity':>17s} {'Defects/KLOC':>13s}"
    )
    for i in best:
        print(
            f"{ids[i]:>8s} {score[i]:8.2f} {kloc[i]:8.2f} {effort[i]:15.1f} {productivity[i]:17.2f} {density[i]:13.1f}"
        )
    mid_prod = med(productivity)
    mid_dens = med(density)
    print(f"Typical productivity: {mid_prod:.2f}, with defect density {mid_dens:.2f}")
    print(
        f"Project {ids[best[0]]} delivered {productivity[best[0]] / mid_prod:.0f} times the typical output"
    )


def best_types(productivity, rely):
    print(ASK_B)
    groups = {}
    for i, r in enumerate(rely):
        groups.setdefault(r, []).append(i)
    print(f"{'Type':>11s} {'Projects':>9s} {'Mean Prod':>13s} {'Median Prod':>15s}")
    for r in ["l", "n", "h", "vh"]:
        idx = groups.get(r, [])
        if not idx:
            continue
        avg = mean(productivity[i] for i in idx)
        mid = med(productivity[i] for i in idx)
        print(f"{NAMES[r]:>11s} {len(idx):9d} {avg:13.2f} {mid:15.2f}")


def main():
    kloc, effort, defects, ids, rely = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, DEFECTS),
        col(header, rows, IDX),
        col(header, rows, RELY),
    )
    productivity = [k / e for k, e in zip(kloc, effort)]  # kloc/time
    density = [d / k for k, d in zip(kloc, defects)]  # defect/kloc

    print("Productivity = KLOC/Effort\n")
    top_projects(productivity, density, kloc, effort, defects, ids)
    print()
    best_types(productivity, rely)


if __name__ == "__main__":
    main()
