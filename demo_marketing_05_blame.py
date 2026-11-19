from lib import read_csv, col, effect, percentile, purchases, contrast

header, rows = read_csv('data/Marketing_Analytics.csv')

LABELS = {
    'ACCEPTEDCMPOVERALL': 'past campaigns accepted',
    'ACCEPTEDCMP1': 'accepted campaign 1',
    'ACCEPTEDCMP2': 'accepted campaign 2',
    'ACCEPTEDCMP3': 'accepted campaign 3',
    'ACCEPTEDCMP4': 'accepted campaign 4',
    'ACCEPTEDCMP5': 'accepted campaign 5',
    'MNTTOTAL': 'total spending',
    'MNTREGULARPRODS': 'regular product spending',
    'MNTWINES': 'wine spending',
    'MNTMEATPRODUCTS': 'meat spending',
    'MNTGOLDPRODS': 'gold product spending',
    'NUMCATALOGPURCHASES+': 'buys by catalog',
    'NUMWEBPURCHASES+': 'buys online',
    'RECENCY': 'days since last purchase',
    'CUSTOMER_DAYS+': 'days as a customer',
    'INCOME': 'income',
    'KIDHOME': 'kids at home',
    'TEENHOME': 'teenagers at home',
    'AGE': 'age',
}

def ignored_campaign(header, rows):
    resp = col(header, rows, 'RESPONSE+')
    ignored = [i for i in range(len(rows)) if resp[i] == 0]
    responded = [i for i in range(len(rows)) if resp[i] == 1]

    near_copies = ('MNTREGULARPRODS', 'ACCEPTEDCMP1', 'ACCEPTEDCMP2', 'ACCEPTEDCMP3', 'ACCEPTEDCMP4', 'ACCEPTEDCMP5')
    names = [n for n in header if n not in ('RESPONSE+', 'Z_COSTCONTACT', 'Z_REVENUE') + near_copies]
    res = contrast(header, rows, ignored, responded, names)
    stats = {name: (ma, mb, d) for name, ma, mb, d in res}

    print(f"Question 1: what do the {len(ignored)} customers who ignored the last campaign have in common? (against the {len(responded)} who said yes; all {len(names)} columns compared)")
    print(f"  {'':26s} {'ignored':>10s} {'responded':>10s}  {'delta':>5s}  effect")
    shown = 0
    for name, ma, mb, d in res:
        if abs(d) < 0.147:
            continue
        shown += 1
        print(f"  {LABELS.get(name, name):26s} {ma:10.2f} {mb:10.2f}  {d:+5.2f}  {effect(d)}")
        if shown == 8:
            break

    past = stats['ACCEPTEDCMPOVERALL']
    spend = stats['MNTTOTAL']
    catalog = stats['NUMCATALOGPURCHASES+']
    recent = stats['RECENCY']
    print(f"In short: they are low-engagement, lapsing customers. They said yes to barely any past campaign ({past[0]:.2f} vs {past[1]:.2f} accepted), they spend only {spend[0]/spend[1]:.0%} as much (${spend[0]:.0f} vs ${spend[1]:.0f}), they buy by catalog {catalog[0]:.1f} vs {catalog[1]:.1f} times and they have gone {recent[0] - recent[1]:.0f} days longer without shopping ({recent[0]:.0f} vs {recent[1]:.0f} days).")
    print(f"ignored_campaign = ignored is RESPONSE+ == 0; {len(names)} columns ranked by |Cliff's delta|, shown once at least small (>= 0.147), top 8; ACCEPTEDCMP1-5 and MNTREGULARPRODS left out as near-copies of ACCEPTEDCMPOVERALL and MNTTOTAL")

def website_browsers(header, rows):
    visits = col(header, rows, 'NUMWEBVISITSMONTH+')
    buys = purchases(header, rows)

    visit_cut = percentile(visits, 0.75)
    buy_cut = percentile(buys, 0.25)

    heavy = [i for i in range(len(rows)) if visits[i] >= visit_cut]
    browsers = [i for i in heavy if buys[i] <= buy_cut]
    buyers = [i for i in heavy if buys[i] > buy_cut]

    why = [n for n in header if not (n.startswith('MNT') or n.startswith('NUM') or n.startswith('Z_'))]
    res = contrast(header, rows, browsers, buyers, why)
    stats = {name: (ma, mb, d) for name, ma, mb, d in res}

    print(f"\nQuestion 2: why do some people visit the website a lot but hardly ever buy? ({len(heavy)} heavy visitors, split into {len(browsers)} who rarely buy and {len(buyers)} who do; {len(why)} possible explanations compared)")
    print(f"  {'':26s} {'browsers':>10s} {'buyers':>10s}  {'delta':>5s}  effect")
    for name, ma, mb, d in res:
        if abs(d) < 0.147:
            continue
        print(f"  {LABELS.get(name, name):26s} {ma:10.2f} {mb:10.2f}  {d:+5.2f}  {effect(d)}")

    income = stats['INCOME']
    kid = stats['KIDHOME']
    teen = stats['TEENHOME']
    days = stats['CUSTOMER_DAYS+']
    age = stats['AGE']
    print(f"In short: they browse but cannot afford much. The people who look and do not buy earn {1 - income[0]/income[1]:.0%} less (${income[0]:,.0f} vs ${income[1]:,.0f}, a {effect(income[2])} difference), they have more small kids at home ({kid[0]:.1f} vs {kid[1]:.1f}) and fewer teenagers ({teen[0]:.1f} vs {teen[1]:.1f}), they joined us {days[1] - days[0]:.0f} days more recently and they are {age[1] - age[0]:.0f} years younger.")

    trap = contrast(header, rows, browsers, buyers, ['MNTTOTAL', 'MNTREGULARPRODS', 'MNTMEATPRODUCTS'])
    print(f"(If the MNT*/NUM* columns had been left in, the list would have been topped by {LABELS[trap[0][0]]} at delta {trap[0][3]:+.2f}, {LABELS[trap[1][0]]} {trap[1][3]:+.2f} and {LABELS[trap[2][0]]} {trap[2][3]:+.2f} -- but those columns just restate 'buys little', which is how the two groups were defined in the first place.)")
    print(f"website_browsers = heavy visitor is NUMWEBVISITSMONTH+ >= {visit_cut:g} (top 25%); browser is web+catalog+store purchases <= {buy_cut:g} (bottom 25% of all customers); MNT*, NUM* and Z_* left out because they only repeat 'buys little'")

if __name__ == "__main__":
    ignored_campaign(header, rows)
    website_browsers(header, rows)
