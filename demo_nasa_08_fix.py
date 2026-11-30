from lib import col, nasa_vectors, read_csv, NASA_COLS_SUBSET, neighbors

header, rows = read_csv("./data/nasa93dem.csv")
KLOC, EFFORT, DEFECTS, IDS = "Kloc+", "Effort-", "Defects-", "idX"
ASK_A = "This proposal looks set to run over budget. What is the smallest change that would bring it in line?"
ASK_B = "One team keeps shipping buggy code. What is the cheapest change that would make them look like our best teams?"
PROPOSAL = "81"


def better_version(outcome, label, ids, k=5):
    i = ids.index(PROPOSAL)
    others = [x for x in range(len(rows)) if x != i]
    close = neighbors(nasa_vectors(header, rows), i, others, k)
    better = min(close, key=lambda x: outcome[x])
    print(
        f" project {PROPOSAL}: {outcome[i]:.1f} {label}"
        + f"\n most similar better project {ids[better]} ({outcome[better]:.1f}):"
    )
    for c in NASA_COLS_SUBSET:
        v = col(header, rows, c)
        if v[i] != v[better]:
            print(f"  {c}: {v[i]} vs. {v[better]}")


def main():
    kloc, effort, defects, ids = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, DEFECTS),
        col(header, rows, IDS),
    )
    rate = [e / k for k, e in zip(kloc, effort)]
    defects = [d / k for k, d in zip(kloc, defects)]

    print(ASK_A)
    better_version(rate, "staff-months/KLOC", ids)
    print()
    print(ASK_B)
    better_version(defects, "defects/KLOC", ids)


if __name__ == "__main__":
    main()
