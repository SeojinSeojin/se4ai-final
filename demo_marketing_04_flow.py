"""Replay historical profiles as sign-ups and learn from later feedback."""

from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

import ezr


ARCHIVE_SIZE = 400
PANEL_SIZE = 200
BATCH_SIZE = 100
COUPON_SHARE = 0.20
MAX_CHANGED_SHARE = 0.05
STABLE_CHECKS = 3
PRIOR_SIZE = 25

# Use fields that could be collected on the sign-up form.
SIGNUP_FIELDS = {"INCOME", "AGE", "KIDHOME", "TEENHOME"}


class CouponModel:
    def __init__(self, header, archive):
        self.profile = ezr.Tbl([
            [name if name in SIGNUP_FIELDS else name + "X" for name in header],
            *archive,
        ])
        self.features = self.profile.x
        goals = {col.txt: col.at for col in ezr.Tbl([header]).y}
        self.response = goals["RESPONSE+"]
        self.tenure = goals["CUSTOMER_DAYS+"]
        self.purchases = [
            goals[name] for name in (
                "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"
            )
        ]
        self.purchase_scale = self.scale(self.purchase_count(row) for row in archive)
        self.tenure_scale = self.scale(row[self.tenure] for row in archive)
        self.overall = ezr.Num()
        self.groups = defaultdict(ezr.Num)
        for row in archive:
            self.learn(row)

    @staticmethod
    def scale(values):
        known = [value for value in values if value != "?"]
        return max(1, 2 * median(known)) if known else 1

    def purchase_count(self, row):
        counts = [row[index] for index in self.purchases]
        return "?" if "?" in counts else sum(counts)

    def keys(self, row):
        for col in self.features:
            value = row[col.at]
            if value == "?":
                continue
            if col.txt in {"AGE", "INCOME"}:
                value = int(ezr.norm(col, value) * 5)
            yield col.at, value

    def learn(self, row):
        response, purchases, tenure = (
            row[self.response], self.purchase_count(row), row[self.tenure]
        )
        if "?" in (response, purchases, tenure):
            return
        score = (
            0.60 * response
            + 0.25 * min(1, purchases / self.purchase_scale)
            + 0.15 * min(1, tenure / self.tenure_scale)
        )
        ezr.add(self.overall, score)
        for key in self.keys(row):
            ezr.add(self.groups[key], score)

    def score(self, signup):
        baseline = ezr.mid(self.overall)
        estimates = []
        for key in self.keys(signup):
            group = self.groups.get(key)
            if group is not None:
                estimates.append(
                    (group.n * ezr.mid(group) + PRIOR_SIZE * baseline)
                    / (group.n + PRIOR_SIZE)
                )
        return sum(estimates) / len(estimates) if estimates else baseline


def panel_decisions(model, panel):
    scores = [model.score(signup) for signup in panel]
    # Strict comparison keeps a tie at the cutoff from exceeding the panel budget.
    cutoff = sorted(scores, reverse=True)[int(len(scores) * COUPON_SHARE)]
    return cutoff, tuple(score > cutoff for score in scores)


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    header = next(source)
    rows = list(source)
    Random(42).shuffle(rows)
    archive = rows[:ARCHIVE_SIZE]
    stream = rows[ARCHIVE_SIZE + PANEL_SIZE:]
    model = CouponModel(header, archive)

    def signup(row):
        return {col.at: row[col.at] for col in model.features}

    panel = [signup(row) for row in rows[ARCHIVE_SIZE:ARCHIVE_SIZE + PANEL_SIZE]]
    cutoff, anchor = panel_decisions(model, panel)

    print("Coupon advice for new sign-ups")
    print(f"Historical replay in shuffled order, starting with {len(archive)} customer records.")
    print("Each decision uses only income, age and household information.")
    print("The score favors past campaign response, then purchases and time as a customer.")
    print("Time as a customer is a stand-in for retention. The data do not show coupon lift.")
    print(f"The cutoff targets up to {COUPON_SHARE:.0%} of a fixed comparison group.")
    print("The share sent in the sign-up stream can vary.")
    print(f"We update after advising each group of up to {BATCH_SIZE} sign-ups, using their recorded outcomes.")
    print()

    sent = 0
    checks = 0
    stable_at = None
    for start in range(0, len(stream), BATCH_SIZE):
        batch = stream[start:start + BATCH_SIZE]
        for number, row in enumerate(batch, start + 1):
            send = model.score(signup(row)) > cutoff
            sent += send
            print(f"Sign-up {number:04d}  {'Send a coupon' if send else 'Skip the coupon'}")

        for row in batch:
            model.learn(row)
        cutoff, current = panel_decisions(model, panel)
        changed = sum(old != new for old, new in zip(anchor, current))
        if changed / len(panel) <= MAX_CHANGED_SHARE:
            checks += 1
            if checks == STABLE_CHECKS:
                stable_at = start + len(batch)
        else:
            anchor = current
            checks = 0
            stable_at = None
        print(f"Progress after {start + len(batch):,} sign-ups  "
              f"{changed}/{len(panel)} comparison decisions differ from the current baseline.")

    print(f"\nCoupon recommendation  Send to {sent:,} of {len(stream):,} sign-ups "
          f"({sent / len(stream):.1%}).")
    print(f"Stability rule  At most {MAX_CHANGED_SHARE:.0%} of comparison decisions may "
          f"differ from the same baseline for {STABLE_CHECKS} updates in a row.")
    if stable_at is None:
        print(f"Have we seen enough? No. The advice did not meet that rule through the end "
              f"of this replay of {len(stream):,} sign-ups.")
    else:
        print(f"Have we seen enough? Yes, after {stable_at:,} new sign-ups. "
              "The advice stayed within that limit through the end of the replay.")


if __name__ == "__main__":
    main()
