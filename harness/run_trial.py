#!/usr/bin/env python3
"""Run one (treatment, trial): one fresh `claude -p` call per step, then commit + tag.

Usage:
  python harness/run_trial.py --treatment 2 --trial 1                # all 30 steps
  python harness/run_trial.py --treatment 2 --trial 1 --domains 1    # pilot: first domain only
  python harness/run_trial.py --treatment 2 --trial 1 --dry-run      # print prompts, call nothing

Re-running the same command resumes after the last tag (e.g. after a usage limit).
"""
import argparse, ast, json, os, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_steps, load_rules, plan, tag_name, branch_name, git

ALLOWED_IMPORTS = {
    "plain": set(),
    "sklearn": {"sklearn", "numpy", "pandas", "scipy"},
    "ezr": {"ezr"},
}


def preflight(allow_api_key):
    problems = []
    if os.environ.get("ANTHROPIC_API_KEY") and not allow_api_key:
        problems.append("ANTHROPIC_API_KEY is set: claude would bill the API, not your plan. Unset it, or pass --allow-api-key.")
    if (Path.home() / ".claude" / "CLAUDE.md").exists():
        problems.append("~/.claude/CLAUDE.md exists: it would leak into every trial. Move it away.")
    if subprocess.run(["which", "claude"], capture_output=True).returncode != 0:
        problems.append("`claude` CLI not found on PATH.")
    if problems:
        sys.exit("Preflight failed:\n- " + "\n- ".join(problems))


def no_claude_md_above(path: Path):
    for p in [path, *path.parents]:
        if (p / "CLAUDE.md").exists():
            sys.exit(f"Found {p/'CLAUDE.md'}: Claude Code would read it. Pick another worktree_root.")


def build_prompt(cfg, steps, tcfg, key, asks, demo):
    dom = steps["domains"][key]
    rules = load_rules()
    reuse = "reuse" if tcfg["reuse"] else cfg["no_reuse_mode"]
    text = (ROOT / "prompts" / "template.md").read_text().format(
        client=dom["client"], data=dom["data"],
        asks="\n".join(f"- {a}" for a in asks),
        library_rule=rules["library"][tcfg["library"]],
        reuse_rule=rules["reuse"][reuse], demo=demo)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def import_violations(wt: Path, changed, library):
    """Third-party imports that the treatment's library rule forbids."""
    local = {p.stem for p in wt.glob("**/*.py")}
    allowed = ALLOWED_IMPORTS[library] | local | set(sys.stdlib_module_names)
    bad = set()
    for f in changed:
        try:
            tree = ast.parse((wt / f).read_text())
        except Exception:
            continue
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                mods = [n.module]
            bad |= {m.split(".")[0] for m in mods if m.split(".")[0] not in allowed}
    return sorted(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treatment", type=int, required=True, choices=range(1, 7))
    ap.add_argument("--trial", type=int, required=True)
    ap.add_argument("--domains", type=int, default=3, help="run only the first N domains")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-api-key", action="store_true")
    a = ap.parse_args()

    cfg, steps = load_config(), load_steps()
    tcfg = cfg["treatments"][str(a.treatment)]

    branch = branch_name(a.treatment, a.trial)
    wt = Path(cfg["worktree_root"]) / branch
    log_path = ROOT / "results" / "logs" / f"{branch}.jsonl"

    if a.dry_run:
        for d, s, key, skill, asks in plan(cfg, steps):
            if d > a.domains: break
            demo = f"demo_{key}_{s:02d}_{skill.replace('+', '_')}.py"
            print(f"===== {tag_name(a.treatment, a.trial, d, s)}\n{build_prompt(cfg, steps, tcfg, key, asks, demo)}")
        return

    preflight(a.allow_api_key)
    wt.parent.mkdir(parents=True, exist_ok=True)
    no_claude_md_above(wt.parent)
    if not wt.exists():
        exists = git("branch", "--list", branch)
        git("worktree", "add", str(wt), branch) if exists else \
            git("worktree", "add", "-b", branch, str(wt), tcfg["base"])
    existing = set(git("tag", "--list", f"{branch}-*").split())

    for d, s, key, skill, asks in plan(cfg, steps):
        if d > a.domains: break
        tag = tag_name(a.treatment, a.trial, d, s)
        if tag in existing:
            continue
        demo = f"demo_{key}_{s:02d}_{skill.replace('+', '_')}.py"
        prompt = build_prompt(cfg, steps, tcfg, key, asks, demo)
        print(f"[{time.strftime('%H:%M:%S')}] {tag} ({skill}) ...", flush=True)

        t0 = time.time()
        cmd = ["claude", "-p", prompt, "--model", cfg["model"], "--output-format", "json",
               "--allowedTools", *cfg["allowed_tools"]]
        try:
            p = subprocess.run(cmd, cwd=wt, capture_output=True, text=True, timeout=cfg["claude_timeout_sec"])
        except subprocess.TimeoutExpired:
            sys.exit(f"claude timed out on {tag}. Re-run to retry this step.")
        try:
            out = json.loads(p.stdout)
        except json.JSONDecodeError:
            out = {"raw": p.stdout[-2000:]}
        if p.returncode != 0 or out.get("is_error"):
            sys.exit(f"claude failed on {tag} (usage limit?). Nothing tagged. Re-run later to resume.\n"
                     f"{p.stderr[-1500:]}\n{str(out)[-1500:]}")

        git("add", "-A", cwd=wt)
        git("commit", "-q", "--allow-empty", "-m", f"{tag}: {skill}", cwd=wt)
        git("tag", tag, cwd=wt)
        changed = [f for f in git("diff", "--name-only", "HEAD~1", "HEAD", cwd=wt).split() if f.endswith(".py")]

        ok, tail = False, ""
        if (wt / demo).exists():
            try:
                r = subprocess.run([sys.executable, demo], cwd=wt, capture_output=True, text=True,
                                   timeout=cfg["demo_timeout_sec"])
                ok, tail = r.returncode == 0, (r.stdout + r.stderr)[-800:]
            except subprocess.TimeoutExpired:
                tail = "demo timed out"
        else:
            tail = f"{demo} was not created"

        rec = {"tag": tag, "treatment": a.treatment, "trial": a.trial, "domain": d, "skill_idx": s,
               "domain_key": key, "skill": skill, "model": cfg["model"], "seconds": round(time.time() - t0),
               "cost_usd_est": out.get("total_cost_usd"), "usage": out.get("usage"),
               "demo": demo, "demo_ok": ok, "demo_tail": tail,
               "import_violations": import_violations(wt, changed, tcfg["library"]),
               "when": time.strftime("%Y-%m-%d %H:%M:%S")}
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"    demo_ok={ok} violations={rec['import_violations']} {rec['seconds']}s")

    print(f"Done. Push with:\n  git push origin {branch} 'refs/tags/{branch}-*:refs/tags/{branch}-*'")


if __name__ == "__main__":
    main()
