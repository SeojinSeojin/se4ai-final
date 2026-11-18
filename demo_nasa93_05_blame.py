"""Compare NASA93 projects on relative effort and recorded defects per KLOC."""

from collections import Counter
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_customers
from demo_nasa93_04_flow import estimates


LABELS = dict(
    prec="Familiarity with similar projects", flex="Development flexibility",
    resl="Architecture and risk resolution", team="Team cohesion",
    pmat="Process maturity", rely="Required software reliability",
    data="Database size rating", cplx="Product complexity",
    ruse="Required reusability", docu="Documentation requirements",
    time="Runtime constraint", stor="Memory constraint",
    pvol="Platform volatility", acap="Analyst capability",
    pcap="Programmer capability", pcon="Staff continuity",
    apex="Application experience", plex="Platform experience",
    ltex="Language and tool experience", tool="Use of software tools",
    site="Multisite development support", sced="Schedule rating",
)
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")


def describe(first, second, first_label, second_label, unit):
    if not first or not second:
        print("Too few eligible projects to compare both groups.")
        return
    for group, label in ((first, first_label), (second, second_label)):
        print(f"  {label}: {len(group)} projects, median "
              f"{median(score for score, _ in group):.2f} {unit}, "
              f"median size {median(row[SIZE] for _, row in group):g} thousand lines.")

    contrasts = []
    for field, label in LABELS.items():
        left, right = [
            Counter(
                "tight" if field in {"time", "stor"} and row[field] in {"h", "vh", "xh"}
                else row[field]
                for _, row in group if row[field] is not None
            )
            for group in (first, second)
        ]
        left_total, right_total = sum(left.values()), sum(right.values())
        candidates = [
            (left[level] / left_total - right[level] / right_total, level)
            for level in left.keys() | right.keys()
            if left_total and right_total and left[level] + right[level] >= 4
        ]
        if candidates:
            gap, level = max(candidates, key=lambda pair: (abs(pair[0]), pair[1] == "tight", pair[1]))
            contrasts.append((abs(gap), label, level, left[level], left_total,
                              right[level], right_total))

    print("  Largest rating differences among projects with known ratings")
    print("  High through extra-high runtime and memory constraints count as tight.")
    for _, label, level, left, left_total, right, right_total in sorted(
        contrasts, reverse=True
    )[:5]:
        print(f"    {label}, {RATINGS.get(level, level)}: "
              f"{left}/{left_total} {first_label.lower()} vs "
              f"{right}/{right_total} {second_label.lower()}.")


def main():
    rows = [row for _, row in read_customers(DATA) if row[SIZE] is not None and row[SIZE] > 0]
    effort_rows = [row for row in rows if row[EFFORT] is not None and row[EFFORT] > 0]
    effort = sorted(
        ((row[EFFORT] / estimates(row[SIZE], effort_rows[:i] + effort_rows[i + 1:])[0], row)
         for i, row in enumerate(effort_rows) if len(effort_rows) > 1),
        key=lambda entry: entry[0],
    )
    print("1. What do the projects furthest over budget have in common?")
    print("Approved budgets are unavailable. The stand-in budget is the median staff-months")
    print("of up to ten other projects closest in delivered size using ratios of code sizes.")
    print("Compare the top quarter of actual-to-benchmark ratios above 1 with projects")
    print("that met or came in below their benchmark. Include ties at the cutoff.")
    if effort:
        cutoff = effort[3 * len(effort) // 4][0]
        describe([entry for entry in effort if entry[0] >= cutoff and entry[0] > 1],
                 [entry for entry in effort if entry[0] <= 1],
                 "Most over benchmark", "At or under benchmark", "times benchmark effort")
    else:
        print("Too few eligible projects to estimate a benchmark.")

    print("\n2. What distinguishes projects with more bugs per thousand lines?")
    print("Compare the top and bottom quarters by recorded defects per thousand delivered")
    print("lines, including ties at the cutoffs. The dataset gives recorded defect counts.")
    density = sorted(
        ((row[DEFECTS] / row[SIZE], row) for row in rows if row[DEFECTS] is not None),
        key=lambda entry: entry[0],
    )
    if density and density[0][0] < density[-1][0]:
        low = density[(len(density) - 1) // 4][0]
        high = density[3 * len(density) // 4][0]
        if low < high:
            describe([entry for entry in density if entry[0] >= high],
                     [entry for entry in density if entry[0] <= low],
                     "High defect density", "Low defect density", "defects per thousand lines")
        else:
            print("The quarter cutoffs coincide, so distinct groups are unavailable.")
    else:
        print("Too little variation in recorded defect density for a comparison.")
    print("The ratings can move together. These comparisons show associations and leave")
    print("the causes and the timing of defect discovery unresolved.")


if __name__ == "__main__":
    main()
