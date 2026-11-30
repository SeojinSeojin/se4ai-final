from lib import col, read_csv, percentile, compare_shares

KLOC, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
COLS = [
    "pmat",
    "rely",
    "data",
    "cplx",
    "time",
    "stor",
    "pvol",
    "acap",
    "pcap",
    "apex",
    "plex",
    "ltex",
    "tool",
    "sced",
]
header, rows = read_csv("./data/nasa93dem.csv")
ASK_A = "What do our most over-budget projects have in common that the on-budget ones don't?"
ASK_B = "Why do some projects ship far more bugs per thousand lines than others?"


def blame(rate, label):
    cut = percentile(rate, 0.75)
    bad = [i for i, x in enumerate(rate) if x >= cut]
    good = [i for i, x in enumerate(rate) if x < cut]
    print(
        f"Worst {len(bad)} projects ({label} >= {cut:.1f}) vs the other {len(good)}:"
    )

    for c, v, a, b in compare_shares(header, rows, bad, good, COLS)[:5]:
        print(f" {c}={v}: {a:.0%} vs {b:.0%}")


def main():
    kloc, effort, defects = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, DEFECTS),
    )
    print(ASK_A)
    blame([e / k for k, e in zip(kloc, effort)], "effort/KLOC")
    print()
    print(ASK_B)
    blame([d / k for k, d in zip(kloc, defects)], "defects/KLOC")


if __name__ == "__main__":
    main()
