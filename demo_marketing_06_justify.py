from lib import read_csv, col, mean, vectors, split, neighbors, reasons, contrast
from demo_marketing_05_blame import LABELS

header, rows = read_csv('data/Marketing_Analytics.csv')

PHRASE = {
    'ACCEPTEDCMPOVERALL': 'they accepted {x:.0f} of the last 5 campaigns (responders average {mb:.1f}, ignorers {ma:.1f})',
    'MNTTOTAL': 'they have spent ${x:,.0f} with us in total (responders average ${mb:,.0f}, ignorers ${ma:,.0f})',
    'NUMCATALOGPURCHASES+': 'they have bought by catalog {x:.0f} times (responders average {mb:.1f}, ignorers {ma:.1f})',
    'MNTMEATPRODUCTS': 'they have spent ${x:,.0f} on meat (responders average ${mb:,.0f}, ignorers ${ma:,.0f})',
    'RECENCY': 'they last shopped {x:.0f} days ago (responders average {mb:.0f} days, ignorers {ma:.0f} days)',
    'CUSTOMER_DAYS+': 'they have been a customer for {x:,.0f} days (responders average {mb:,.0f}, ignorers {ma:,.0f})',
    'MNTWINES': 'they have spent ${x:,.0f} on wine (responders average ${mb:,.0f}, ignorers ${ma:,.0f})',
    'MNTGOLDPRODS': 'they have spent ${x:,.0f} on gold products (responders average ${mb:,.0f}, ignorers ${ma:,.0f})',
    'NUMWEBPURCHASES+': 'they have bought online {x:.0f} times (responders average {mb:.1f}, ignorers {ma:.1f})',
    'INCOME': 'they earn ${x:,.0f} a year (responders average ${mb:,.0f}, ignorers ${ma:,.0f})',
    'MNTFRUITS': 'they have spent ${x:,.0f} on fruit (responders average ${mb:,.0f}, ignorers ${ma:,.0f})',
    'TEENHOME': 'they have {x:.0f} teenagers at home (responders average {mb:.1f}, ignorers {ma:.1f})',
    'MNTSWEETPRODUCTS': 'they have spent ${x:,.0f} on sweets (responders average ${mb:,.0f}, ignorers ${ma:,.0f})',
    'MNTFISHPRODUCTS': 'they have spent ${x:,.0f} on fish (responders average ${mb:,.0f}, ignorers ${ma:,.0f})',
}

SHORT = {
    'INCOME': 'income',
    'MNTTOTAL': 'total spend',
    'ACCEPTEDCMPOVERALL': 'past campaigns',
    'RECENCY': 'days since buy',
    'KIDHOME': 'kids',
    'TEENHOME': 'teens',
}

def plain(name, x, ma, mb):
    text = PHRASE.get(name)
    if text is None:
        return f"they show {x:.2f} on {LABELS.get(name, name)} (responders average {mb:.2f}, ignorers {ma:.2f})"
    return text.format(x=x, ma=ma, mb=mb)

def justify(header, rows):
    feat = [n for n in header if n not in ('RESPONSE+', 'Z_COSTCONTACT', 'Z_REVENUE')]
    X = vectors(header, rows, feat)
    y = col(header, rows, 'RESPONSE+')
    train, test = split(len(rows))

    ignored = [i for i in train if y[i] == 0]
    responded = [i for i in train if y[i] == 1]

    DUP = ['MNTREGULARPRODS', 'ACCEPTEDCMP1', 'ACCEPTEDCMP2', 'ACCEPTEDCMP3', 'ACCEPTEDCMP4', 'ACCEPTEDCMP5']
    explain = [n for n in feat if n not in DUP]
    res = [r for r in contrast(header, rows, ignored, responded, explain) if abs(r[3]) >= 0.147]

    no_c = None
    yes_c = None
    for t in test:
        nb_t = neighbors(X, t, train, 5)
        p_t = mean(y[j] for j in nb_t)
        if no_c is None and p_t < 0.3:
            no_c = (t, p_t, nb_t)
        if yes_c is None and p_t >= 0.3:
            yes_c = (t, p_t, nb_t)
        if no_c is not None and yes_c is not None:
            break

    no_t, no_p, no_nb = no_c
    rs = reasons(header, rows, no_t, res, top=8)
    against = [r for r in rs if r[4] == 'a']
    favour = [r for r in rs if r[4] == 'b']

    print(f"Question 1: why is customer #{no_t} not worth contacting? ({len(ignored)} non-responders against {len(responded)} responders, all from the training data only; {len(res)} columns really separate them)")
    print(f"Customer #{no_t}: don't call. {sum(y[j] for j in no_nb):.0f} of their 5 most similar customers said yes ({no_p:.0%}).")
    print("Why, in plain words:")
    for name, x, ma, mb, side in against:
        print(f"- {plain(name, x, ma, mb)}")
    for k, (name, x, ma, mb, side) in enumerate(favour):
        lead = 'One thing in their favour' if k == 0 else 'Also in their favour'
        print(f"{lead}: {plain(name, x, ma, mb)}")
    print(f"Even so, {len(against)} of the {len(rs)} strongest differences point the same way, so the few favourable details are exceptions, not a reason to spend money on a call.")

    yes_t, yes_p, yes_nb = yes_c
    SHOW = ['INCOME', 'MNTTOTAL', 'ACCEPTEDCMPOVERALL', 'RECENCY', 'KIDHOME', 'TEENHOME']
    vals = {c: col(header, rows, c) for c in SHOW}

    print(f"\nQuestion 2: why is customer #{yes_t} worth contacting?")
    print(f"Customer #{yes_t}: call. {sum(y[j] for j in yes_nb):.0f} of their 5 most similar customers said yes ({yes_p:.0%}), against {mean(y):.0%} of customers in general.")
    print(f"  {'':11s} " + ' '.join(f"{SHORT[c]:>13s}" for c in SHOW) + "  answered")
    print(f"  {'this one':11s} " + ' '.join(f"{vals[c][yes_t]:>13,.0f}" for c in SHOW) + "  ?")
    for j in yes_nb:
        print(f"  {'#' + str(j):11s} " + ' '.join(f"{vals[c][j]:>13,.0f}" for c in SHOW) + f"  {'said yes' if y[j] == 1 else 'said no'}")

    print(f"What they have in common: ${mean(vals['INCOME'][j] for j in yes_nb):,.0f} income on average, ${mean(vals['MNTTOTAL'][j] for j in yes_nb):,.0f} spent with us, {mean(vals['ACCEPTEDCMPOVERALL'][j] for j in yes_nb):.1f} of the last 5 campaigns accepted, and only {mean(vals['KIDHOME'][j] + vals['TEENHOME'][j] for j in yes_nb):.1f} children at home.")
    print(f"In the end this customer {'did' if y[yes_t] == 1 else 'did not'} respond, so the advice {'held up' if y[yes_t] == 1 else 'was wrong'}.")

    print(f"justify = the same kNN as 1-2 (k=5, yes when at least 30% of the 5 look-alikes responded), explained with the {len(res)} columns whose |Cliff's delta| >= 0.147 between non-responders and responders; near-copies (ACCEPTEDCMP1-5, MNTREGULARPRODS) left out, and only training customers are used so the excuse never peeks at the test answers")

if __name__ == "__main__":
    justify(header, rows)
