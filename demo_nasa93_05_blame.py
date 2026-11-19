"""Compare NASA projects with large effort overruns or high defect density."""

from collections import Counter
from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import fit, predict


FACTORS = {
    "prec": "familiarity with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "product complexity",
    "ruse": "required reuse",
    "docu": "documentation match to project needs",
    "time": "execution time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development rating",
    "sced": "schedule",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high",
               xh="extra high")


def contrasts(columns, high, reference):
    """Show ratings with the largest positive gaps in observed prevalence."""
    findings = []
    for column in columns:
        counts = [Counter(row[column.at] for row, _ in group if row[column.at] != "?")
                  for group in (high, reference)]
        high_counts, ref_counts = counts
        n_high, n_ref = map(sum, (high_counts.values(), ref_counts.values()))
        if min(n_high, n_ref) < 5:
            continue
        for rating, count in high_counts.items():
            other = ref_counts[rating]
            gap = count / n_high - other / n_ref
            if count >= 5 and gap > 0:
                findings.append((gap, column.txt, rating, count, n_high, other, n_ref))

    print("Most overrepresented ratings in the higher-risk group")
    for _, name, rating, count, n_high, other, n_ref in sorted(findings, reverse=True)[:4]:
        print(f"  {FACTORS.get(name, name).capitalize()} rated {RATINGS.get(rating, rating)} "
              f"— {count}/{n_high} ({count / n_high:.0%}) vs "
              f"{other}/{n_ref} ({other / n_ref:.0%}).")
    if not findings:
        print("  No rating met the minimum of five higher-risk projects.")


def report(columns, scores, reference_limit, unit, high_label, reference_label, fmt):
    if len(scores) < 2:
        print("Too few projects have enough data for this comparison.")
        return
    cutoff = quantiles([score for _, score in scores], method="inclusive")[2]
    high = [(row, score) for row, score in scores if score >= cutoff and score > reference_limit]
    reference = [(row, score) for row, score in scores if score <= reference_limit]
    print(f"Highest quarter starts at {cutoff:{fmt}} {unit}. The comparison group "
          f"is at or below {reference_limit:{fmt}} {unit}.")
    for group, label in ((high, high_label), (reference, reference_label)):
        if group:
            typical = median(score for _, score in group)
            print(f"  {label} ({len(group)} projects) had a median of {typical:{fmt}} {unit}.")
    if high and reference:
        contrasts(columns, high, reference)


def main():
    table = ezr.Tbl(ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv")))
    size, effort, defects = map(table.names.index, ("Kloc+", "Effort-", "Defects-"))
    features = {column.txt for column in table.x} | {"Kloc+"}
    sized = [row for row in table.rows if row[size] != "?" and row[size] > 0]

    print("What do the biggest budget overruns have in common?")
    print("Approved budgets are unavailable. For each project, we estimate a budget")
    print("from the average effort of up to 30 other projects with similar size and")
    print("ratings. An overrun is the percentage by which actual effort exceeds that estimate.")
    overruns = []
    for index, row in enumerate(sized):
        if row[effort] == "?":
            continue
        model = fit(table, sized[:index] + sized[index + 1:], features, {"Effort-"})
        budget = predict(model, row)["Effort-"]
        if budget is not None and budget > 0:
            overruns.append((row, (row[effort] - budget) / budget))
    report(table.x, overruns, 0, "relative to estimated budget", "Biggest overruns",
           "At or under estimated budget", "+.0%")

    print("\nWhy do some projects have far more bugs per thousand lines?")
    print("We divide recorded defects by thousands of lines of code for each project.")
    print("The records do not specify which defects were present at release.")
    density = [(row, row[defects] / row[size]) for row in sized if row[defects] != "?"]
    if density:
        report(table.x, density, median(score for _, score in density),
               "defects per thousand lines", "Highest defect density",
               "Median defect density or lower", ".1f")
    else:
        print("No projects have both recorded defects and positive size.")

    print("\nRating comparisons use known values and rank differences in percentage points.")
    print("These historical patterns can flag projects for review. Ratings can occur")
    print("together, and the records alone cannot establish what caused the outcomes.")


if __name__ == "__main__":
    main()
