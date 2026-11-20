#!/usr/bin/env python3
"""New code per step, from git tags only. Writes results/loc.csv.

new_loc = lines added in *.py files between a tag and the tag before it
(a modified line counts as added, a deleted line counts nothing).
The first step of a trial is measured against its base branch.

Usage: python harness/measure.py [--fetch] [--prefix EXP]
  --prefix EXP measures experiment EXP (tags EXP/treatment..., logs results/logs/EXP/)
  and writes results/loc-EXP.csv. Without it: the default unprefixed experiment.
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, tag_re, pfx, load_config, load_steps, git


def added_lines(a, b, cwd=ROOT):
    total = 0
    for line in git("diff", "--numstat", a, b, "--", "*.py", cwd=cwd).splitlines():
        add = line.split("\t")[0]
        if add.isdigit():
            total += int(add)
    return total


def base_ref(name, cwd=ROOT):
    for ref in (name, f"origin/{name}"):
        if git("rev-parse", "--verify", "--quiet", ref, cwd=cwd, check=False):
            return ref
    raise RuntimeError(f"base branch {name} not found")


def load_logs(prefix=""):
    logs = {}
    for f in (ROOT / "results" / "logs" / prefix.strip("/")).glob("*.jsonl"):
        for line in f.read_text().splitlines():
            rec = json.loads(line)
            logs[rec["tag"]] = rec
    return logs


def measure(cwd=ROOT, cfg=None, steps=None, prefix=""):
    cfg, steps = cfg or load_config(), steps or load_steps()
    runs, rx = defaultdict(list), tag_re(prefix)
    for tag in git("tag", "--list", f"{pfx(prefix)}treatment*", cwd=cwd).split():
        m = rx.match(tag)
        if m:
            t, r, d, s = map(int, m.groups())
            runs[(t, r)].append((d, s, tag))
    rows = []
    for (t, r), tags in sorted(runs.items()):
        tags.sort()
        prev = git("merge-base", base_ref(cfg["treatments"][str(t)]["base"], cwd), tags[0][2], cwd=cwd)
        for d, s, tag in tags:
            rows.append({"treatment": t, "trial": r, "domain": d,
                         "domain_key": cfg["domain_order"][d - 1], "skill_idx": s,
                         "skill": steps["domains"][cfg["domain_order"][d - 1]]["steps"][s - 1]["skill"], "tag": tag,
                         "new_loc": added_lines(prev, tag, cwd)})
            prev = tag
    trial_tot, dom_tot = defaultdict(int), defaultdict(int)
    for x in rows:
        trial_tot[(x["treatment"], x["trial"])] += x["new_loc"]
        dom_tot[(x["treatment"], x["trial"], x["domain"])] += x["new_loc"]
    for x in rows:
        tt, dt = trial_tot[(x["treatment"], x["trial"])], dom_tot[(x["treatment"], x["trial"], x["domain"])]
        x["pct_of_trial"] = round(100 * x["new_loc"] / tt, 2) if tt else 0
        x["pct_of_domain"] = round(100 * x["new_loc"] / dt, 2) if dt else 0
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="git fetch --tags first")
    ap.add_argument("--prefix", default="", help="experiment name (see run_trial.py --prefix)")
    a = ap.parse_args()
    if a.fetch:
        git("fetch", "--all", "--tags")
    rows, logs = measure(prefix=a.prefix), load_logs(a.prefix)
    for x in rows:
        rec = logs.get(x["tag"], {})
        x["agent"] = rec.get("agent", "")
        x["demo_ok"] = rec.get("demo_ok", "")
        x["import_violations"] = ";".join(rec.get("import_violations", []))
        x["seconds"] = rec.get("seconds", "")
        x.update({k: (rec.get("usage") or {}).get(k, "") for k in ("input_tokens", "output_tokens")})
    out = ROOT / "results" / (f"loc-{a.prefix.strip('/')}.csv" if a.prefix else "loc.csv")
    if not rows:
        sys.exit("No treatment tags found.")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
