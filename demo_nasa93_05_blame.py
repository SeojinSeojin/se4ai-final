"""Compare effort and defect outliers in the NASA93 project records."""

from math import exp, log
from pathlib import Path
from statistics import linear_regression, median

import ezr


RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
DRIVERS = {
    "prec": "precedent for similar work", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required software reliability",
    "data": "database size rating", "cplx": "product complexity",
    "ruse": "required reusability", "docu": "documentation requirements",
    "time": "execution time constraint", "stor": "main storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "applications experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool support",
    "site": "multisite development support", "sced": "schedule rating",
}


def contrasts(table, high, reference):
    """Rank the most overrepresented rating per driver by prevalence gap."""
    high_table = ezr.clone(table, high)
    ref_table = ezr.clone(table, reference)
    findings = []
    for col in high_table.x:
        other = ref_table.cols[col.at]
        if not isinstance(col, ezr.Sym) or not other.n:
            continue
        candidates = []
        for rating, count in col.has.items():
            ref_count = other.has.get(rating, 0)
            gap = count / col.n - ref_count / other.n
            if count >= 4 and gap > 0:
                label = f"{DRIVERS[col.txt]} rated {RATINGS.get(rating, rating)}"
                candidates.append((gap, label, count, col.n, ref_count, other.n))
        if candidates:
            findings.append(max(candidates))
    for _, label, count, total, ref_count, ref_total in sorted(findings, reverse=True)[:4]:
        print(f"  {label.capitalize()} occurred in {count}/{total} vs "
              f"{ref_count}/{ref_total} projects with a recorded rating.")


def effort_report(table, size, effort):
    rows = [row for row in table.rows if row[size] != "?" and row[size] > 0
            and row[effort] != "?" and row[effort] > 0]
    sizes = [log(row[size]) for row in rows]
    efforts = [log(row[effort]) for row in rows]
    scored = []
    for i, row in enumerate(rows):
        slope, intercept = linear_regression(
            sizes[:i] + sizes[i + 1:], efforts[:i] + efforts[i + 1:]
        )
        scored.append((exp(efforts[i] - intercept - slope * sizes[i]), row))

    scored.sort(key=lambda item: item[0], reverse=True)
    high = scored[:len(scored) // 4]
    reference = sorted(scored, key=lambda item: abs(log(item[0])))[:len(high)]
    print(f"1. Which projects ran furthest above expected effort? ({len(rows)} projects)")
    print("   Planned budgets are absent, so actual overruns cannot be measured.")
    print("   I estimated typical staff-months from software size using the other")
    print("   projects for each estimate. I compared the highest quarter by")
    print("   actual-to-expected effort with the quarter closest to expected effort.")
    print(f"   Median actual effort was {median(ratio for ratio, _ in high):.1f} times "
          f"expected in the high group and {median(ratio for ratio, _ in reference):.1f} "
          "times expected in the comparison group.")
    contrasts(table, [row for _, row in high], [row for _, row in reference])


def defects_report(table, size, defects):
    scored = [(row[defects] / row[size], row) for row in table.rows
              if row[size] != "?" and row[size] > 0 and row[defects] != "?"]
    scored.sort(key=lambda item: item[0])
    count = len(scored) // 4
    low, high = scored[:count], scored[-count:]
    print(f"\n2. What goes with more defects per thousand lines? ({len(scored)} projects)")
    print(f"   The highest-rate quarter had a median of "
          f"{median(rate for rate, _ in high):.1f} recorded defects per thousand lines,")
    print(f"   versus {median(rate for rate, _ in low):.1f} in the lowest-rate quarter.")
    contrasts(table, [row for _, row in high], [row for _, row in low])
    print("   The records do not distinguish defects found before and after release.")
    print("   Both comparisons show associations. Ratings can occur together, so")
    print("   these records cannot isolate what caused extra effort or defects.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = (table.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    effort_report(table, size, effort)
    defects_report(table, size, defects)


if __name__ == "__main__":
    main()
