"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import check_lockfile, sha256_file, tree_sha256, verify_harness_pin

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    # TODO(Block 3.13 – budget cap N21-N23): round up to the cent without float noise
    runs = sum(int(s["full_runs"]) for s in sprint_plan["sprints"].values()) + int(sprint_plan["regression_runs"])
    raw = full_run_cost_usd * runs * (1.0 + float(sprint_plan["safety_margin"]))
    cents = math.ceil(round(raw, 6) * 100)
    return cents / 100.0


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    guard = load_yaml(CONFIG / "eval_config.yaml")["guardrails"]
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    rel = baseline["reliability"]
    econ = baseline["economics"]
    # TODO(Block 3.14 – build manifest): fill every field; refuse an unpinned benchmark or a wrong lockfile
    if tree_sha256(BENCH_DIR) != pin["tree_sha256"]:
        raise ValueError("benchmark tree hash does not match PIN.json — refusing to freeze")
    lock = check_lockfile(ROOT / "requirements.lock")
    if not lock["ok"]:
        raise ValueError(f"lockfile mismatch: {lock['mismatches']}")

    task_file = SLICES / "retail_dev_task_ids.json"
    task_sha = sha256_file(task_file)
    sums_ok = False
    for line in (SLICES / "SHA256SUMS").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel_path = line.split(maxsplit=1)
        if rel_path.lstrip("*") == "retail_dev_task_ids.json":
            sums_ok = digest.lower() == task_sha
            break
    if not sums_ok:
        raise ValueError("retail_dev_task_ids.json sha256 does not match SHA256SUMS")

    task_ids = json.loads(task_file.read_text())["task_ids"]
    excluded_ids = {e["id"] for e in exclusions}
    hpin = json.loads((HARNESS_DIR / "PIN.json").read_text())
    hverify = verify_harness_pin(HARNESS_DIR)
    hgit = harness_commit_sha()
    prompt_path = ROOT / registry["harnesses"][harness]["system_prompt"]
    sprint = load_yaml(CONFIG / "sprint_plan.yaml")
    cap = compute_budget_cap(econ["full_run_cost_usd"], sprint)
    frozen = frozen_at or datetime.now(ICT).isoformat(timespec="seconds")

    return {
        "team_name": team_name,
        "frozen_at": frozen,
        "benchmark": {
            "name": "tau2-bench-retail",
            "version": pin.get("version"),
            "repo_commit_sha": pin["commit_sha"],
            "tree_sha256": pin["tree_sha256"],
            "task_ids_file": "slices/retail_dev_task_ids.json",
            "task_ids_sha256": task_sha,
            "total_tasks": len(task_ids),
            "evaluated_tasks": len(task_ids) - len(excluded_ids),
            "audit_exclusions": exclusions,
        },
        "harness": {
            "profile": harness,
            "git_commit_sha": hgit["sha"],
            "sha_source": hgit["source"],
            "dirty": hgit["dirty"],
            "release_sha": hpin["release_sha"],
            "release_tree_match": hverify["ok"],
            "system_prompt": str(prompt_path.relative_to(ROOT).as_posix()),
            "system_prompt_sha256": sha256_file(prompt_path),
        },
        "models": {
            "target_model": registry["targets"][model]["snapshot"],
            "target_params": registry["targets"][model]["params"],
            "user_simulator": registry["simulators"][simulator]["snapshot"],
            "simulator_params": registry["simulators"][simulator]["params"],
        },
        "protocol": {
            "k": int(k),
            "n_trials": int(n_trials),
            "max_turns": guard["max_turns"],
            "max_retries": guard["max_retries"],
            "hard_budget_cap_usd_n21_n23": cap,
        },
        "baseline_metrics": {
            "pass_1": round(float(rel["pass_1"]), 4),
            "pass_k": round(float(rel["pass_k"]), 4),
            "ci_95_pass_k": [round(float(x), 4) for x in rel["pass_k_bootstrap_ci"]],
            "cost_per_solved_task_usd": round(float(econ["cost_per_solved_task_usd"]), 4),
            "latency_per_solved_task_sec": round(float(econ["latency_per_solved_task_sec"]), 2),
            "p95_latency_sec": round(float(econ["p95_latency_sec"]), 2),
            "eval_overhead_usd": round(float(econ["eval_overhead_usd"]), 4),
            "full_run_cost_usd": round(float(econ["full_run_cost_usd"]), 4),
        },
        "environment": {
            "python": lock["python"],
            "requirements_lock_sha256": sha256_file(ROOT / "requirements.lock"),
            "installed": lock["packages"],
        },
    }


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    # TODO(Block 3.15 – validate manifest): Gate 4 checks listed in the docstring
    problems: list[str] = []
    name = m.get("team_name")
    if not name or "<" in str(name) or ">" in str(name):
        problems.append("team_name missing or placeholder")
    try:
        dt = datetime.fromisoformat(str(m.get("frozen_at")))
        if dt.tzinfo is None:
            problems.append("frozen_at missing timezone offset")
    except Exception:
        problems.append("frozen_at not ISO-8601")

    bench = m.get("benchmark") or {}
    harness = m.get("harness") or {}
    models = m.get("models") or {}
    protocol = m.get("protocol")
    metrics = m.get("baseline_metrics") or {}

    if not SHA1_RE.match(str(bench.get("repo_commit_sha", ""))):
        problems.append("benchmark.repo_commit_sha invalid")
    if not SHA1_RE.match(str(harness.get("git_commit_sha", ""))):
        problems.append("harness.git_commit_sha invalid")
    if not SHA256_RE.match(str(bench.get("task_ids_sha256", ""))):
        problems.append("benchmark.task_ids_sha256 invalid")
    if not SHA256_RE.match(str(harness.get("system_prompt_sha256", ""))):
        problems.append("harness.system_prompt_sha256 invalid")

    for key in ("target_model", "user_simulator"):
        val = str(models.get(key, ""))
        if not val or "latest" in val or "preview" in val:
            problems.append(f"models.{key} invalid: {val!r}")

    if not isinstance(protocol, dict):
        problems.append("protocol missing")
    else:
        k, n = protocol.get("k"), protocol.get("n_trials")
        if not (isinstance(k, int) and isinstance(n, int) and 1 <= k <= n):
            problems.append(f"protocol k/n_trials invalid: k={k!r} n={n!r}")
        if not (isinstance(protocol.get("hard_budget_cap_usd_n21_n23"), (int, float))
                and protocol["hard_budget_cap_usd_n21_n23"] > 0):
            problems.append("hard_budget_cap_usd_n21_n23 must be > 0")

    for key in ("pass_1", "pass_k"):
        v = metrics.get(key)
        if not isinstance(v, (int, float)) or not (0 <= v <= 1):
            problems.append(f"baseline_metrics.{key} out of range")
    ci = metrics.get("ci_95_pass_k")
    if not (isinstance(ci, (list, tuple)) and len(ci) == 2):
        problems.append("ci_95_pass_k malformed")
    else:
        lo, hi = ci
        pk = metrics.get("pass_k")
        if not (lo <= pk <= hi):
            problems.append("pass_k outside ci_95_pass_k")
    for key in ("cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec", "eval_overhead_usd"):
        v = metrics.get(key)
        if not isinstance(v, (int, float)) or v < 0:
            problems.append(f"baseline_metrics.{key} must be >= 0")

    for e in bench.get("audit_exclusions") or []:
        if "id" not in e or e.get("reason") not in {"Ambiguous-Instruction", "Checker-Bug"}:
            problems.append(f"bad audit exclusion entry: {e!r}")

    if harness.get("dirty") is True:
        problems.append("harness.dirty is True")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
