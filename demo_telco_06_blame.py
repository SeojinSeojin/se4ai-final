"""Compare long-tenured customers and examine paperless billing by demographic."""

from collections import Counter, defaultdict
from statistics import median

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SEGMENTS, display
from demo_telco_03_remember import print_rate


def long_tenure(rows):
    groups = [
        [row for row in rows if 36 <= row["tenure"] < 60 and row["churn"] == "Yes"],
        [row for row in rows if row["tenure"] >= 60 and row["churn"] == "No"],
        [row for row in rows if 36 <= row["tenure"] < 60 and row["churn"] == "No"],
    ]
    print("What separates customers who leave after several years from longer-tenured stayers?")
    print(f"Comparing {len(groups[0]):,} leavers at 36–59 months with "
          f"{len(groups[1]):,} customers still with us at 60+ months.")
    print(f"The third column shows {len(groups[2]):,} stayers at 36–59 months for comparison.")
    print(f"  {'Characteristic':36}{'Left 36–59':>12}{'Stayed 60+':>12}{'Stayed 36–59':>14}")
    bills = [median(row["MonthlyCharges-"] for row in group
                    if row["MonthlyCharges-"] is not None) for group in groups]
    print(f"  {'Median monthly bill':36}" + "".join(f"${bill:>9.2f}  " for bill in bills))
    gaps = []
    for field, label in SEGMENTS.items():
        if field not in rows[0]:
            continue
        counts = [Counter(row[field] for row in group if row[field] is not None)
                  for group in groups]
        if all(counts):
            for value in counts[0]:
                shares = [count[value] / sum(count.values()) for count in counts]
                gaps.append((shares[0] - shares[1], f"{label} ({display(value)})", shares))
    print("The five traits below were most overrepresented among leavers compared with 60+ month stayers.")
    for _, label, shares in sorted(gaps, reverse=True)[:5]:
        print(f"  {label:36}" + "".join(f"{share:>12.1%}" for share in shares))


def billing_comparison(rows):
    print("\nIs paperless billing linked to higher churn in high-risk demographics?")
    overall = sum(row["churn"] == "Yes" for row in rows) / len(rows)
    print(f"High-risk groups are demographic categories above the overall churn rate ({overall:.1%}).")
    print("Groups can overlap. The adjusted comparison gives both billing groups the same mix")
    print("of contract types, internet services and one-year tenure bands.")
    differences = []
    for field in ("SeniorCitizen", "partner", "dependents", "gender"):
        values = sorted({row[field] for row in rows if row[field] is not None})
        for value in values:
            group = [row for row in rows if row[field] == value]
            rate = sum(row["churn"] == "Yes" for row in group) / len(group)
            if rate <= overall:
                continue
            print(f"{SEGMENTS[field]} ({display(value)}) | {rate:.1%} overall")
            strata = defaultdict(lambda: defaultdict(Counter))
            for row in group:
                key = row["contract"], row["internetService"], row["tenure"] // 12
                strata[key][row["paperlessBilling"]][row["churn"]] += 1
            options = ("Yes", "No")
            weighted = dict.fromkeys(options, 0.0)
            covered = 0
            for counts in strata.values():
                totals = {option: sum(counts[option].values()) for option in options}
                if all(totals.values()):
                    weight = sum(totals.values())
                    covered += weight
                    for option in options:
                        weighted[option] += weight * counts[option]["Yes"] / totals[option]
            for option, label in zip(options, ("Paperless", "Paper")):
                print_rate(label, Counter(row["churn"] for row in group
                                          if row["paperlessBilling"] == option))
            if covered:
                paperless, paper = (weighted[option] / covered for option in options)
                differences.append(paperless - paper)
                print(f"  Adjusted: {paperless:.1%} paperless vs {paper:.1%} paper "
                      f"({100 * (paperless - paper):+.1f} percentage points, "
                      f"{covered:,} customers in groups with both billing options)")
    if differences and min(differences) > 0:
        print("Paperless customers had higher adjusted churn in every group shown.")
    print("These records show an association. They cannot establish what would happen")
    print("if a customer switched billing options.")


def main():
    rows = [
        {**row, "tenure": int(row["tenure"])}
        for _, row in read_moot(DATA)
        if row["churn"] in ("Yes", "No") and row["tenure"] is not None
    ]
    long_tenure(rows)
    billing_comparison(rows)


if __name__ == "__main__":
    main()
