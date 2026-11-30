from statistics import median as med

from lib import col, read_csv, compare

header, rows = read_csv("./data/nasa93dem.csv")
KLOC, EFFORT, DEFECTS, ACAP, SCED = "Kloc+", "Effort-", "Defects-", "acap", "sced"
ASK_A = "Do projects staffed with our top-rated analysts really need less effort, or is that just noise?"
ASK_B = "Does squeezing a project's schedule really produce buggier software, or is that just folklore?"


def top_analysts_helps(rate, acap):
    print(ASK_A)
    top_analyst_projects = [rate[i] for i, a in enumerate(acap) if a == "vh"]
    rest = [rate[i] for i, a in enumerate(acap) if a != "vh"]
    delta, size, p, _ = compare(top_analyst_projects, rest)
    diff_of_meds = med(top_analyst_projects) - med(rest)
    print(f" Top analysts: {diff_of_meds:+.1f} staff-months/KLOC compared to the rest ({size} difference)")
    print(f" delta = {delta:.2f}, p = {p:.2f}")


def squeezing_produces_bugs(density, sced):
    print(ASK_B)
    squeezed_projects = [density[i] for i, s in enumerate(sced) if s == "l"]
    rest = [density[i] for i, s in enumerate(sced) if s == "n"]
    delta, size, p, _ = compare(squeezed_projects, rest)
    diff_of_meds = med(squeezed_projects) - med(rest)
    print(f" Squeezed: {diff_of_meds:+.1f} defects/KLOC compared to the rest ({size} difference)")
    print(f" delta = {delta:.2f}, p = {p:.2f}")

def main():
    kloc, effort, defects, acap, sced = (
        col(header, rows, KLOC),
        col(header, rows, EFFORT),
        col(header, rows, DEFECTS),
        col(header, rows, ACAP),
        col(header, rows, SCED),
    )
    rate = [e / k for k, e in zip(kloc, effort)]
    density = [d / k for k, d in zip(kloc, defects)]

    top_analysts_helps(rate, acap)
    print()
    squeezing_produces_bugs(density, sced)


if __name__ == "__main__":
    main()
