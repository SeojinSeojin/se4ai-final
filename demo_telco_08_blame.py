"""Rank single churn indicators and compare fiber with DSL."""

from bisect import bisect_right
from collections import defaultdict
from statistics import quantiles

import ezr
from demo_telco_01_remember import DATA, label, tenure_band
from demo_telco_03_remember import report
from demo_telco_05_blame import matched_comparison


def strongest_indicator(rows, header, churn):
    ranked = []
    for at, name in enumerate(header):
        if at == churn or name == "customerID" or name.endswith("X"):
            continue
        known = [row for row in rows if row[at] not in ("?", "")]
        if not known:
            continue
        cuts = ()
        if isinstance(ezr.Col(name), ezr.Num) and len({row[at] for row in known}) > 4:
            cuts = quantiles((row[at] for row in known), n=4)
        groups = defaultdict(ezr.Sym)
        for row in known:
            value = row[at]
            if name == "tenure":
                value = tenure_band(value)
            elif cuts:
                value = bisect_right(cuts, value)
            ezr.add(groups[value], row[churn])
        overall = ezr.adds((row[churn] for row in known), ezr.Sym())
        gain = ezr.div(overall) - sum(group.n * ezr.div(group)
                                      for group in groups.values()) / overall.n
        ranked.append((gain * len(known) / len(rows), name, groups))
    _, winner, groups = max(ranked)
    title = {"contract": "Contract type", "tenure": "Time as a customer"}.get(winner, winner)

    print("Which single customer fact tells us the most about churn?")
    print(f"  {title} was the strongest signal in these records.")
    for value, outcomes in sorted(groups.items()):
        report(label(value), outcomes)
    print("  We ranked each field by how much it reduced uncertainty about who left.")
    print("  We excluded account IDs, grouped tenure into 0–12, 13–24 and 25+ months,")
    print("  grouped numeric fields with many values into quarters, and gave fields")
    print("  less weight when more customers had missing answers.")


def internet_answer(rows, column, churn):
    service, tenure = map(column, ("internetService", "tenure"))
    controls = [column(name) for name in ("contract", "SeniorCitizen", "partner", "dependents")]
    totals = defaultdict(ezr.Sym)
    profiles = defaultdict(lambda: defaultdict(ezr.Sym))
    fiber, dsl = "Fiber_optic", "DSL"
    for row in rows:
        option = row[service]
        if option not in (fiber, dsl, "No"):
            continue
        ezr.add(totals[option], row[churn])
        values = [row[at] for at in controls]
        if option != "No" and all(v not in ("?", "") for v in [*values, row[tenure]]):
            key = (*values, tenure_band(row[tenure]))
            ezr.add(profiles[key][option], row[churn])

    print("\nDoes faster internet reduce churn?")
    for option, title in ((fiber, "Fiber"), (dsl, "DSL"), ("No", "No internet service")):
        report(title, totals[option])
    pairs = [(group[fiber], group[dsl]) for group in profiles.values()
             if fiber in group and dsl in group]
    if pairs:
        a, b, _ = matched_comparison(pairs)
        count = sum(first.n + second.n for first, second in pairs)
        print(f"  Among {count:,} comparable accounts, {a:.1%} of fiber customers left")
        print(f"  versus {b:.1%} of DSL customers ({100 * (a - b):+.1f} percentage points).")
        print("  We compared customers with the same contract and tenure band, senior")
        print("  status, and partner and dependent status. Customer profiles with more")
        print("  accounts on both services counted more.")
    print("  Fiber customers left more often in this snapshot. The records show service")
    print("  type and cannot establish whether a speed upgrade would change churn.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    churn = header.index("churn")
    rows = [row for row in source if row[churn] in ("Yes", "No")]
    strongest_indicator(rows, header, churn)
    internet_answer(rows, header.index, churn)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
