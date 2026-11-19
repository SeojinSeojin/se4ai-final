#!/usr/bin/env python3
"""Run one (treatment, trial): one fresh headless agent call per step (claude -p or codex exec), then commit + tag.

Usage:
  python harness/run_trial.py --treatment 2 --trial 1                # all 30 steps
  python harness/run_trial.py --treatment 2 --trial 1 --domains 1    # pilot: first domain only
  python harness/run_trial.py --treatment 2 --trial 1 --dry-run      # print prompts, call nothing
  python harness/run_trial.py --treatment 2 --trial 1 --agent codex  # use Codex CLI instead of Claude Code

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


AGENTS = {
    # memory file each agent reads automatically, API-key env var that would bill per token
    "claude": {"md": "CLAUDE.md", "home_md": Path.home() / ".claude" / "CLAUDE.md", "key": "ANTHROPIC_API_KEY"},
    "codex": {"md": "AGENTS.md", "home_md": Path.home() / ".codex" / "AGENTS.md", "key": "OPENAI_API_KEY"},
}


def preflight(agent, allow_api_key):
    ag, problems = AGENTS[agent], []
    if os.environ.get(ag["key"]) and not allow_api_key:
        problems.append(f"{ag['key']} is set: {agent} would bill the API, not your plan. Unset it, or pass --allow-api-key.")
    if ag["home_md"].exists():
        problems.append(f"{ag['home_md']} exists: it would leak into every trial. Move it away.")
    if subprocess.run(["which", agent], capture_output=True).returncode != 0:
        problems.append(f"`{agent}` CLI not found on PATH.")
    elif agent == "codex":
        st = subprocess.run(["codex", "login", "status"], capture_output=True, text=True, timeout=60)
        if st.returncode != 0:
            problems.append("codex is not logged in: run `codex login` (with your ChatGPT plan).")
    if problems:
        sys.exit("Preflight failed:\n- " + "\n- ".join(problems))


def no_memory_file_above(agent, path: Path):
    md = AGENTS[agent]["md"]
    for p in [path, *path.parents]:
        if (p / md).exists():
            sys.exit(f"Found {p/md}: {agent} would read it. Pick another worktree_root.")


def call_agent(agent, cfg, prompt, wt):
    """One fresh headless session. Returns (ok, diagnostics, cost_usd, usage)."""
    if agent == "claude":
        cmd = ["claude", "-p", prompt, "--model", cfg["model"], "--output-format", "json",
               "--allowedTools", *cfg["allowed_tools"]]
    else:
        cmd = ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
               "--sandbox", "workspace-write", "-C", str(wt)]
        if cfg.get("codex_model"):
            cmd += ["-m", cfg["codex_model"]]
        cmd.append(prompt)
    try:
        p = subprocess.run(cmd, cwd=wt, capture_output=True, text=True, timeout=cfg["agent_timeout_sec"])
    except subprocess.TimeoutExpired:
        return False, "timed out", None, None
    if agent == "claude":
        try:
            out = json.loads(p.stdout)
        except json.JSONDecodeError:
            out = {"result": p.stdout[-1500:]}
        ok = p.returncode == 0 and not out.get("is_error")
        return ok, f"{out.get('result', '')}\n{p.stderr[-800:]}", out.get("total_cost_usd"), out.get("usage")
    # codex: JSONL events, one per line
    usage, errors, diagnostics = None, [], []
    for line in p.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "usage" in ev:
            usage = ev["usage"]
        kind = str(ev.get("type", ""))
        if "error" in kind or "failed" in kind:
            errors.append(json.dumps(ev)[:500])
        if kind == "item.completed":
            item = ev.get("item", {})
            if item.get("type") == "agent_message":
                diagnostics.append(item.get("text", "")[-1500:])
            elif item.get("type") == "command_execution" and item.get("exit_code") not in (None, 0):
                diagnostics.append(f"{item.get('command', '')[:500]}\n{item.get('aggregated_output', '')[-800:]}")
    ok = p.returncode == 0 and not errors
    return ok, "\n".join([*errors, *diagnostics[-5:], p.stderr[-800:]]).strip(), None, usage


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
    ap.add_argument("--agent", choices=["claude", "codex"], help="default: config.json 'agent'")
    a = ap.parse_args()

    cfg, steps = load_config(), load_steps()
    tcfg = cfg["treatments"][str(a.treatment)]
    agent = a.agent or cfg.get("agent", "claude")

    branch = branch_name(a.treatment, a.trial)
    wt = Path(cfg["worktree_root"]) / branch
    log_path = ROOT / "results" / "logs" / f"{branch}.jsonl"

    if a.dry_run:
        for d, s, key, skill, asks in plan(cfg, steps):
            if d > a.domains: break
            demo = f"demo_{key}_{s:02d}_{skill.replace('+', '_')}.py"
            print(f"===== {tag_name(a.treatment, a.trial, d, s)}\n{build_prompt(cfg, steps, tcfg, key, asks, demo)}")
        return

    preflight(agent, a.allow_api_key)
    wt.parent.mkdir(parents=True, exist_ok=True)
    for ag in AGENTS:
        no_memory_file_above(ag, wt.parent)
    if not wt.exists():
        exists = git("branch", "--list", branch)
        git("worktree", "add", str(wt), branch) if exists else \
            git("worktree", "add", "-b", branch, str(wt), tcfg["base"])
    existing = set(git("tag", "--list", f"{branch}-*").split())
    if agent == "codex" and sys.platform == "linux" and any(
        d <= a.domains and tag_name(a.treatment, a.trial, d, s) not in existing
        for d, s, *_ in plan(cfg, steps)
    ):
        try:
            probe = subprocess.run(
                ["codex", "sandbox", "-c", 'sandbox_mode="workspace-write"', "--",
                 sys.executable, "-c",
                 "import tempfile; tempfile.TemporaryFile(dir='.').close()"],
                cwd=wt, capture_output=True, text=True, timeout=30,
            )
        except subprocess.TimeoutExpired:
            sys.exit(f"Codex sandbox write check timed out in {wt}. No agent call was made.")
        if probe.returncode != 0:
            sys.exit(f"Codex sandbox write check failed in {wt}. No agent call was made.\n"
                     f"{(probe.stdout + probe.stderr).strip()}")

    for d, s, key, skill, asks in plan(cfg, steps):
        if d > a.domains: break
        tag = tag_name(a.treatment, a.trial, d, s)
        if tag in existing:
            continue
        demo = f"demo_{key}_{s:02d}_{skill.replace('+', '_')}.py"
        prompt = build_prompt(cfg, steps, tcfg, key, asks, demo)
        print(f"[{time.strftime('%H:%M:%S')}] {tag} ({skill}) ...", flush=True)

        t0 = time.time()
        ok_call, err, cost, usage = call_agent(agent, cfg, prompt, wt)
        if not ok_call:
            sys.exit(f"{agent} failed on {tag}. Nothing tagged. Fix the cause, then re-run to resume.\n{err.strip()}")
        if not (wt / demo).is_file():
            sys.exit(f"{agent} did not create {demo} in {wt}. Nothing tagged for {tag}.\n{err.strip()}")

        git("add", "-A", cwd=wt)
        git("commit", "-q", "--allow-empty", "-m", f"{tag}: {skill}", cwd=wt)
        git("tag", tag, cwd=wt)
        changed = [f for f in git("diff", "--name-only", "HEAD~1", "HEAD", cwd=wt).split() if f.endswith(".py")]

        try:
            r = subprocess.run([sys.executable, demo], cwd=wt, capture_output=True, text=True,
                               timeout=cfg["demo_timeout_sec"])
            ok, tail = r.returncode == 0, (r.stdout + r.stderr)[-800:]
        except subprocess.TimeoutExpired:
            ok, tail = False, "demo timed out"

        rec = {"tag": tag, "treatment": a.treatment, "trial": a.trial, "domain": d, "skill_idx": s,
               "domain_key": key, "skill": skill, "agent": agent, "model": cfg["model"] if agent == "claude" else (cfg.get("codex_model") or "codex-default"), "seconds": round(time.time() - t0),
               "cost_usd_est": cost, "usage": usage,
               "demo": demo, "demo_ok": ok, "demo_tail": tail,
               "import_violations": import_violations(wt, changed, tcfg["library"]),
               "when": time.strftime("%Y-%m-%d %H:%M:%S")}
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"    demo_ok={ok} violations={rec['import_violations']} {rec['seconds']}s")

    print(f"Done. Push with:\n  git push origin {branch} 'refs/tags/{branch}-*:refs/tags/{branch}-*'")


if __name__ == "__main__":
    main()
