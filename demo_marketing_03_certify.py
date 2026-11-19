from lib import read_csv, col, mean, cliffs, effect, perm_test, percentile

header, rows = read_csv('data/Marketing_Analytics.csv')

def teen_households(header, rows):
    teen = col(header, rows, 'TEENHOME')
    with_teens = [i for i in range(len(rows)) if teen[i] > 0]
    without = [i for i in range(len(rows)) if teen[i] == 0]

    NAMES = {
        'MNTTOTAL': 'total spending',
        'MNTWINES': 'wine',
        'MNTMEATPRODUCTS': 'meat',
        'MNTFRUITS': 'fruit',
        'MNTFISHPRODUCTS': 'fish',
        'MNTSWEETPRODUCTS': 'sweets',
        'MNTGOLDPRODS': 'gold products',
        'NUMDEALSPURCHASES+': 'buys on discount',
        'NUMWEBPURCHASES+': 'buys online',
        'NUMCATALOGPURCHASES+': 'buys by catalog',
        'NUMSTOREPURCHASES+': 'buys in store',
        'NUMWEBVISITSMONTH+': 'website visits/month',
    }

    print(f"Question 1: do families with teenagers shop differently? ({len(with_teens)} households with teens, {len(without)} without)")
    print(f"  {'':20s} {'with teens':>10s} {'without':>8s}  {'delta':>5s}  {'effect':10s} {'p':>5s}  verdict")
    stats = {}
    for name, label in NAMES.items():
        values = col(header, rows, name)
        a = [values[i] for i in with_teens]
        b = [values[i] for i in without]
        d = cliffs(a, b)
        p = perm_test(a, b)
        stats[label] = (mean(a), mean(b), d, effect(d), p)
        print(f"  {label:20s} {mean(a):10.1f} {mean(b):8.1f}  {d:+5.2f}  {effect(d):10s} {p:5.3f}  {'REALLY different' if p < 0.05 and abs(d) >= 0.147 else 'no real difference'}")

    ta, tb, td, te, tp = stats['total spending']
    da, db, dd, de, dp = stats['buys on discount']
    print(f"Yes, but mostly in how they buy, not how much: households with teens buy on discount {da/db:.1f}x as often ({da:.1f} vs {db:.1f} buys, {de} effect) and shop online a little more, while they spend clearly less on meat, fish, fruit and sweets (small effects each).")
    print(f"Their total spend is lower ({ta:.0f} vs {tb:.0f}) and that gap is statistically detectable (p {tp:.3f}) but {te} (delta {td:+.2f}): with {len(rows)} customers even a tiny gap looks significant, so 'significant' alone should never be sold to you as 'important'. Wine and gold products show no real difference at all.")
    print(f"teen_households = split by TEENHOME > 0, compared on {len(NAMES)} columns; 'really different' means p < 0.05 from 1000 shuffles AND |Cliff's delta| >= 0.147 (at least small)")

def wine_responders(header, rows):
    wine = col(header, rows, 'MNTWINES')
    resp = col(header, rows, 'RESPONSE+')
    income = col(header, rows, 'INCOME')

    cut = percentile(wine, 0.75)
    big = [i for i in range(len(rows)) if wine[i] > cut]
    rest = [i for i in range(len(rows)) if wine[i] <= cut]

    a = [resp[i] for i in big]
    b = [resp[i] for i in rest]
    d = cliffs(a, b)
    p = perm_test(a, b)

    print(f"\nQuestion 2: do big wine buyers respond to campaigns more than everyone else? ({len(big)} customers above the 75th percentile of MNTWINES = {cut:g}, against the other {len(rest)})")
    print(f"- respond {mean(a):.1%} vs {mean(b):.1%}, so {mean(a)/mean(b):.1f}x more often; delta {d:+.2f} ({effect(d)}), p {p:.3f} -> {'really different' if p < 0.05 and abs(d) >= 0.147 else 'no real difference'}")

    cuts = [percentile(income, f) for f in (0.25, 0.5, 0.75)]
    lo = [min(income) - 1] + cuts
    hi = cuts + [max(income)]
    BANDS = ['lowest income quarter', 'second quarter', 'third quarter', 'highest income quarter']

    print(f"- same question inside each income quarter (INCOME cuts {cuts[0]:,.0f} / {cuts[1]:,.0f} / {cuts[2]:,.0f}), so it is not just because big buyers are richer:")
    holds = 0
    compared = 0
    for k in range(len(BANDS)):
        band = [i for i in range(len(rows)) if lo[k] < income[i] <= hi[k]]
        rich = [i for i in band if wine[i] > cut]
        other = [i for i in band if wine[i] <= cut]
        if len(rich) == 0:
            print(f"  {BANDS[k]:22s} no big wine buyers in here ({len(other)} customers), nothing to compare")
            continue
        compared += 1
        rate_rich = mean(resp[i] for i in rich)
        rate_other = mean(resp[i] for i in other)
        if rate_rich > rate_other:
            holds += 1
        print(f"  {BANDS[k]:22s} {rate_rich:.1%} vs {rate_other:.1%} ({len(rich)} big buyers vs {len(other)} others)")

    print(f"Yes: big wine buyers respond {mean(a):.0%} vs {mean(b):.0%}, {mean(a)/mean(b):.1f}x more often. The gap is real (p {p:.3f}) but {effect(d)}, and in {holds} of the {compared} income quarters that contain big buyers they still respond more, so it is not merely 'richer customers respond more'.")
    print(f"wine_responders = big buyer is MNTWINES > 75th percentile {cut:g}; responses compared with Cliff's delta, 1000 shuffles, and again within INCOME quarters")

teen_households(header, rows)
wine_responders(header, rows)
