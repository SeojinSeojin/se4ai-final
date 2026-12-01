from statistics import median as med

from lib import col, nasa_vectors, read_csv, compare, neighbors

header, rows = read_csv("./data/nasa93dem.csv")
KLOC, EFFORT, DEFECTS, ACAP, PCAP = "Kloc+", "Effort-", "Defects-", "acap", "pcap"

ASK_A = "We estimate effort from code size alone. Does your estimate beat that rule of thumb?"
ASK_B = "Is your advice any better than just staffing every project with our top-rated people?"


def estimate_race(rate, kloc, effort, profiles, k=5):
    default_errs, our_errs = [], []
    for i in range(len(rows)):
        others = [x for x in range(len(rows)) if x != i]
        default_est = med(rate[x] for x in others) * kloc[i]
        our_est = med(rate[x] for x in neighbors(profiles, i, others, k)) * kloc[i]
        default_errs.append(abs(default_est - effort[i]) / effort[i])
        our_errs.append(abs(our_est - effort[i]) / effort[i])
    wins = sum(o < d for o, d in zip(our_errs, default_errs))
    print(f" size-only typical error {med(default_errs):.0%}, ours {med(our_errs):.0%}")
    print(f" ours closer on {wins} of {len(rows)} projects")


def staffing_race(rate, density, acap, pcap):
    our_advice = [i for i in range(len(rows)) if acap[i] == "h" and pcap[i] == "h"]
    top_only = [i for i in range(len(rows)) if acap[i] == "vh" or pcap[i] == "vh"]

    for label, y in (("staff-months/KLOC", rate), ("defects/KLOC", density)):
        a, b = [y[i] for i in our_advice], [y[i] for i in top_only]
        _, size, p, _ = compare(a, b)
        print(
            f" {label}: high-rated {med(a):.1f} vs top-rated {med(b):.1f} ({size} difference, p = {p:.2f})"
        )


def main():
    kloc, effort, defects, acap, pcap = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, DEFECTS),
        col(header, rows, ACAP),
        col(header, rows, PCAP),
    )
    rate = [e / k for k, e in zip(kloc, effort)]
    density = [d / k for k, d in zip(kloc, defects)]
    profiles = nasa_vectors(header, rows)

    print(ASK_A)
    estimate_race(rate, kloc, effort, profiles)
    print()
    print(ASK_B)
    staffing_race(rate, density, acap, pcap)


if __name__ == "__main__":
    main()
