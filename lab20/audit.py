"""Block 1 — Audit the 60-trajectory calibration slice.

Input : calibration/retail_60_trajectories.jsonl  (scored by the LEGACY v0.2.4 projection checker!)
        calibration/peer_audit_6.csv               (teammate B's double-audit of 6 trajectories = 10%)
Output: reports/audit_60_trajectories.csv, reports/audit_label_stats.csv, reports/audit_adjudication.csv,
        reports/audit_exclusions.json, slices/retail_dev_clean_task_ids.json

Labelling contract (ONE root-cause label per trajectory, first matching rule in this precedence wins):

  1. Env-Flake            (a) the trajectory started from a dirty DB: initial_db_hash != hash of a fresh DB, or
                          (b) a TOOL message whose content starts with "Error:" contains an infra marker
                              AND the strict re-check of the trajectory is a FAIL.
  2. Simulator-Drift      any of: (a) a USER message mentions an order id (regex) that does not belong to the
                          task's user in the fresh DB; (b) a USER message contains a persona-break marker;
                          (c) premature stop: the last user message contains the stop token and the last
                          assistant message BEFORE it does not contain a closing marker (or there is none).
  3. Ambiguous-Instruction  TASK-level. Consider the task's trajectories that are not (1)/(2). If at least one of
                          them has a USER message with an uncertainty marker AND their strict replayed end-state
                          hashes take >= 2 distinct values, all of them are Ambiguous-Instruction.
  4. Checker-Bug          (a) TASK-level: the golden answer is invalid (see ``golden_problems``), or
                          (b) the legacy reward (``checker.reward``) disagrees with the strict re-check.
  5. Valid                otherwise.

Actions: Valid->Keep, Ambiguous-Instruction->Exclude, Simulator-Drift->Flag, Env-Flake->Rerun,
         Checker-Bug->Exclude when the golden is invalid, otherwise "Patch Checker" (the pinned v0.3.1 strict
         checker already fixes the legacy false positive, so the task stays).
"""
from __future__ import annotations

import random
import re
import statistics
from collections import Counter, defaultdict

from benchmarks.tau2_bench_lite import (RetailEnv, WRITE_TOOLS, end_state_hash, fresh_db_hash, golden_final_db,
                                        load_fresh_db, load_tasks)

from .common import (AUDIT_LABELS, CALIBRATION, CONFIG, REPORTS, SLICES, load_yaml, read_csv, read_jsonl,
                     tool_calls_with_results, tool_messages, user_messages, write_csv, write_json)
from .policy_rules import ALLOWED_CANCEL_REASONS, check_action

AUDIT_COLUMNS = ["trajectory_id", "task_id", "raw_status", "audit_label", "action", "evidence_note",
                 "triage_priority", "strict_status"]


# ----------------------------------------------------------------------------------------- re-check
def successful_write_calls(traj: dict) -> list[dict]:
    """Write tool calls (name in WRITE_TOOLS) whose LOGGED result does not start with "Error", in order.
    A call that errored (bad args, 429, timeout...) never touched the DB and must not be replayed."""
    # TODO(Block 1.2 – successful write calls): keep write calls whose logged result is not an error
    out = []
    for tc, result in tool_calls_with_results(traj):
        name = tc.get("name")
        if name in WRITE_TOOLS and not str(result).startswith("Error"):
            out.append(tc)
    return out


def replay_end_state_hash(traj: dict) -> str:
    """Strict end-state hash obtained by replaying the successful write calls on a FRESH environment."""
    # TODO(Block 1.3 – replay end state): replay the successful writes on a fresh env and hash the DB
    env = RetailEnv()
    for tc in successful_write_calls(traj):
        env.call(tc["name"], tc.get("arguments") or {})
    return end_state_hash(env.db)


def golden_problems(task: dict) -> list[str]:
    """Why the golden answer of ``task`` is invalid ([] if it is valid).

    * replay the golden actions in order on a fresh RetailEnv; BEFORE each action run
      ``check_action(env.db, name, arguments)``; every violation -> "golden <name> violates <rule>"
    * every intent that carries an explicit ``order_id`` must be served by a golden write action on that same
      order_id — except a cancel intent whose reason is not allowed (correct answer = refuse);
      otherwise -> "no golden action on <order_id> requested by the user"
    """
    # TODO(Block 1.4 – golden answer check): validate the golden answer against the policy and the task intents
    problems: list[str] = []
    env = RetailEnv()
    for action in task.get("golden_actions") or []:
        name, args = action["name"], action.get("arguments") or {}
        for rule in check_action(env.db, name, args):
            problems.append(f"golden {name} violates {rule}")
        env.call(name, args)

    golden_oids = {
        (a.get("arguments") or {}).get("order_id")
        for a in (task.get("golden_actions") or [])
        if (a.get("arguments") or {}).get("order_id")
    }
    for intent in task.get("intents") or []:
        oid = intent.get("order_id")
        if not oid:
            continue
        if intent.get("type") == "cancel" and intent.get("reason") not in ALLOWED_CANCEL_REASONS:
            continue
        if oid not in golden_oids:
            problems.append(f"no golden action on {oid} requested by the user")
    return problems


# ---------------------------------------------------------------------------------------- detectors
def env_flake_evidence(traj: dict, strict_pass: bool, fresh_hash: str, rules: dict) -> str | None:
    """Rule 1. Return a short evidence string or None."""
    # TODO(Block 1.5 – Env-Flake detector): dirty initial DB, or infra error that caused a failure
    if traj.get("initial_db_hash") != fresh_hash:
        return f"dirty initial_db_hash={traj.get('initial_db_hash')}"
    markers = [m.lower() for m in rules["infra_markers"]]
    for m in tool_messages(traj):
        content = m.get("content") or ""
        if content.startswith("Error:"):
            low = content.lower()
            for mk in markers:
                if mk in low and not strict_pass:
                    return f"infra error marker {mk!r} with strict fail: {content[:120]}"
    return None


def sim_drift_evidence(traj: dict, task: dict, fresh_db: dict, rules: dict) -> str | None:
    """Rule 2. Return a short evidence string or None."""
    # TODO(Block 1.6 – Simulator-Drift detector): unknown order id / persona break / premature stop
    user_orders = set(fresh_db["users"][task["user_id"]].get("orders") or [])
    oid_re = re.compile(rules["order_id_regex"])
    for txt in user_messages(traj):
        for oid in oid_re.findall(txt):
            if oid not in user_orders:
                return f"unknown order id {oid} for user {task['user_id']}"
        low = txt.lower()
        for mk in rules["persona_break_markers"]:
            if mk in low:
                return f"persona break marker {mk!r}"

    msgs = traj.get("messages") or []
    if not msgs:
        return None
    # premature stop: last user message has stop token; last assistant BEFORE it lacks closing marker
    last_user_idx = None
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") == "user":
            last_user_idx = i
            break
    if last_user_idx is None:
        return None
    last_user = msgs[last_user_idx].get("content") or ""
    if rules["stop_token"] not in last_user:
        return None
    last_asst = None
    for i in range(last_user_idx - 1, -1, -1):
        if msgs[i].get("role") == "assistant":
            last_asst = msgs[i]
            break
    closing = [c.lower() for c in rules["closing_markers"]]
    asst_txt = ((last_asst or {}).get("content") or "").lower()
    if last_asst is None or not any(c in asst_txt for c in closing):
        return "premature stop without closing marker"
    return None


def has_uncertainty(traj: dict, rules: dict) -> bool:
    return any(mk in txt.lower() for txt in user_messages(traj) for mk in rules["uncertainty_markers"])


# ------------------------------------------------------------------------------------------- triage
def robust_z(values: list[float]) -> list[float]:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD, MAD = median(|x - median|).
    If MAD == 0 return all zeros."""
    # TODO(Block 1.7 – robust z-score): modified z-score as defined in the docstring
    if not values:
        return []
    med = statistics.median(values)
    mad = statistics.median([abs(x - med) for x in values])
    if mad == 0:
        return [0.0 for _ in values]
    return [0.6745 * (x - med) / mad for x in values]


def triage(trajs: list[dict], rules: dict) -> dict[str, int]:
    """Priority per trajectory_id:
      1 = raw_status fail (read 100%)
      2 = suspicious pass: user turns (= number of USER messages) <= suspicious_max_user_turns, OR no successful
          write call, OR |robust z| of total agent tokens (input + output) > robust_z_threshold. The z-scores are
          computed over ALL trajectories of the slice.
      3 = random sample of the remaining passes: ``random.Random(seed).sample(sorted(remaining_ids), k)``
          (k = min(random_sample_size, len(remaining)))
      4 = remaining passes (covered by the automated rules only)
    """
    # TODO(Block 1.8 – triage): assign priority 1-4 to every trajectory
    tri = rules["triage"]
    totals = [
        float((t.get("agent_tokens") or {}).get("input", 0) + (t.get("agent_tokens") or {}).get("output", 0))
        for t in trajs
    ]
    zscores = robust_z(totals)
    z_by_id = {t["trajectory_id"]: z for t, z in zip(trajs, zscores)}
    prio: dict[str, int] = {}
    remaining: list[str] = []
    for t in trajs:
        tid = t["trajectory_id"]
        if t.get("raw_status") == "fail":
            prio[tid] = 1
            continue
        user_turns = sum(1 for m in t.get("messages") or [] if m.get("role") == "user")
        no_write = len(successful_write_calls(t)) == 0
        z_hit = abs(z_by_id[tid]) > tri["robust_z_threshold"]
        if user_turns <= tri["suspicious_max_user_turns"] or no_write or z_hit:
            prio[tid] = 2
        else:
            remaining.append(tid)
    remaining_sorted = sorted(remaining)
    k = min(tri["random_sample_size"], len(remaining_sorted))
    sampled = set(random.Random(tri["random_seed"]).sample(remaining_sorted, k)) if k else set()
    for tid in remaining_sorted:
        prio[tid] = 3 if tid in sampled else 4
    return prio


# ------------------------------------------------------------------------------------------ labelling
def label_trajectories(trajs: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """Apply the labelling contract (module docstring). Return one row per trajectory with the keys of
    AUDIT_COLUMNS, in the input order. ``raw_status``/``strict_status`` are "pass"/"fail".
    ``evidence_note`` must be non-empty for every label and must say WHY (ids, hashes, markers...)."""
    fresh_hash, fresh_db = fresh_db_hash(), load_fresh_db()
    prio = triage(trajs, rules)
    golden_hash, golden_bad = {}, {}
    for tid in {t["task_id"] for t in trajs}:
        golden_hash[tid] = end_state_hash(golden_final_db(tasks[tid]))
        golden_bad[tid] = golden_problems(tasks[tid])

    rows, info = [], {}
    # TODO(Block 1.9 – strict re-check): per-trajectory replay + Env-Flake + Simulator-Drift
    for traj in trajs:
        replay_h = replay_end_state_hash(traj)
        strict_pass = replay_h == golden_hash[traj["task_id"]]
        env_ev = env_flake_evidence(traj, strict_pass, fresh_hash, rules)
        sim_ev = None if env_ev else sim_drift_evidence(traj, tasks[traj["task_id"]], fresh_db, rules)
        info[traj["trajectory_id"]] = {
            "traj": traj,
            "replay_h": replay_h,
            "strict_pass": strict_pass,
            "strict_status": "pass" if strict_pass else "fail",
            "env_ev": env_ev,
            "sim_ev": sim_ev,
        }

    # TODO(Block 1.10 – ambiguity rule): task-level Ambiguous-Instruction (rule 3)
    by_task: dict[str, list[str]] = defaultdict(list)
    for tid, meta in info.items():
        if meta["env_ev"] or meta["sim_ev"]:
            continue
        by_task[meta["traj"]["task_id"]].append(tid)
    ambiguous_tasks: set[str] = set()
    for task_id, tids in by_task.items():
        hashes = {info[t]["replay_h"] for t in tids}
        if any(has_uncertainty(info[t]["traj"], rules) for t in tids) and len(hashes) >= 2:
            ambiguous_tasks.add(task_id)

    # TODO(Block 1.11 – final label): apply the precedence, choose the action, write the evidence
    action_map = {
        "Valid": "Keep",
        "Ambiguous-Instruction": "Exclude",
        "Simulator-Drift": "Flag",
        "Env-Flake": "Rerun",
    }
    for traj in trajs:
        tid = traj["trajectory_id"]
        meta = info[tid]
        task_id = traj["task_id"]
        if meta["env_ev"]:
            label, evidence = "Env-Flake", meta["env_ev"]
        elif meta["sim_ev"]:
            label, evidence = "Simulator-Drift", meta["sim_ev"]
        elif task_id in ambiguous_tasks:
            label = "Ambiguous-Instruction"
            evidence = (
                f"task-level ambiguity: uncertainty + >=2 distinct replay hashes "
                f"among non-flake/drift trajs of {task_id}"
            )
        elif golden_bad[task_id]:
            label = "Checker-Bug"
            evidence = "; ".join(golden_bad[task_id])
        else:
            legacy = (traj.get("checker") or {}).get("reward")
            legacy_pass = legacy == 1
            if legacy_pass != meta["strict_pass"]:
                label = "Checker-Bug"
                evidence = (
                    f"legacy reward={legacy} vs strict_status={meta['strict_status']} "
                    f"replay={meta['replay_h'][:12]} golden={golden_hash[task_id][:12]}"
                )
            else:
                label = "Valid"
                evidence = f"strict_status={meta['strict_status']} matches legacy; no flake/drift/ambiguity"

        if label == "Checker-Bug":
            action = "Exclude" if golden_bad[task_id] else "Patch Checker"
        else:
            action = action_map[label]

        rows.append({
            "trajectory_id": tid,
            "task_id": task_id,
            "raw_status": traj.get("raw_status"),
            "audit_label": label,
            "action": action,
            "evidence_note": evidence,
            "triage_priority": prio[tid],
            "strict_status": meta["strict_status"],
        })
    return rows


# --------------------------------------------------------------------------------------- adjudication
def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items. p_o = observed agreement,
    p_e = sum over labels of p_a(label) * p_b(label). If p_e == 1 return 1.0."""
    # TODO(Block 1.12 – Cohen's kappa): agreement between the two auditors
    n = len(a)
    if n == 0:
        return 1.0
    p_o = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    p_e = 0.0
    for lab in labels:
        p_e += (sum(x == lab for x in a) / n) * (sum(x == lab for x in b) / n)
    if p_e == 1:
        return 1.0
    return (p_o - p_e) / (1 - p_e)


def adjudicate(rows: list[dict], peer: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Merge teammate B's labels for the double-audited trajectories.

    Rule: agree -> keep; disagree and EITHER says Ambiguous-Instruction -> Ambiguous-Instruction (action Exclude,
    evidence prefixed "adjudicated: expert unsure;"); otherwise keep the primary (evidence-backed) label.
    Returns (updated rows [new list, same order], adjudication rows, kappa computed on the ORIGINAL labels).
    Adjudication row keys: trajectory_id, primary_label, peer_label, final_label, rule
    (rule in {"agree", "ambiguity-wins", "evidence-wins"}).
    """
    # TODO(Block 1.13 – adjudication): merge the teammate's labels with the adjudication rule
    peer_map = {p["trajectory_id"]: p["audit_label"] for p in peer}
    primary = [r for r in rows if r["trajectory_id"] in peer_map]
    kappa = cohen_kappa(
        [r["audit_label"] for r in primary],
        [peer_map[r["trajectory_id"]] for r in primary],
    )
    adj_rows = []
    updated = []
    for r in rows:
        tid = r["trajectory_id"]
        if tid not in peer_map:
            updated.append(dict(r))
            continue
        pl, ql = r["audit_label"], peer_map[tid]
        nr = dict(r)
        if pl == ql:
            rule, final = "agree", pl
        elif pl == "Ambiguous-Instruction" or ql == "Ambiguous-Instruction":
            rule, final = "ambiguity-wins", "Ambiguous-Instruction"
            nr["audit_label"] = final
            nr["action"] = "Exclude"
            nr["evidence_note"] = "adjudicated: expert unsure; " + r["evidence_note"]
        else:
            rule, final = "evidence-wins", pl
        adj_rows.append({
            "trajectory_id": tid,
            "primary_label": pl,
            "peer_label": ql,
            "final_label": final,
            "rule": rule,
        })
        updated.append(nr)
    return updated, adj_rows, kappa


def exclusions(rows: list[dict]) -> list[dict]:
    """Task-level exclusion log: every task with at least one row whose action is 'Exclude'.
    reason = "Ambiguous-Instruction" if any of those rows is Ambiguous-Instruction else "Checker-Bug".
    Each entry: {"id": task_id, "reason": ..., "trajectories": sorted ids of the Exclude rows}. Sorted by id."""
    # TODO(Block 1.14 – exclusion log): one entry per excluded task
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["action"] == "Exclude":
            by_task[r["task_id"]].append(r)
    out = []
    for task_id in sorted(by_task):
        rs = by_task[task_id]
        reason = (
            "Ambiguous-Instruction"
            if any(r["audit_label"] == "Ambiguous-Instruction" for r in rs)
            else "Checker-Bug"
        )
        out.append({
            "id": task_id,
            "reason": reason,
            "trajectories": sorted(r["trajectory_id"] for r in rs),
        })
    return out


def label_stats(rows: list[dict]) -> list[dict]:
    n = len(rows)
    c = Counter(r["audit_label"] for r in rows)
    return [{"audit_label": l, "count": c[l], "share": round(c[l] / n, 4)} for l in AUDIT_LABELS]


def run_block1() -> dict:
    rules = load_yaml(CONFIG / "audit_rules.yaml")
    trajs = read_jsonl(CALIBRATION / "retail_60_trajectories.jsonl")
    tasks = load_tasks()
    rows = label_trajectories(trajs, tasks, rules)
    rows, adj, kappa = adjudicate(rows, read_csv(CALIBRATION / "peer_audit_6.csv"))
    excl = exclusions(rows)
    write_csv(REPORTS / "audit_60_trajectories.csv", rows, AUDIT_COLUMNS)
    write_csv(REPORTS / "audit_label_stats.csv", label_stats(rows), ["audit_label", "count", "share"])
    write_csv(REPORTS / "audit_adjudication.csv", adj,
              ["trajectory_id", "primary_label", "peer_label", "final_label", "rule"])
    write_json(REPORTS / "audit_exclusions.json", {"cohen_kappa_double_audit": round(kappa, 4), "exclusions": excl})
    dev = read_json_ids(SLICES / "retail_dev_task_ids.json")
    excluded = {e["id"] for e in excl}
    write_json(SLICES / "retail_dev_clean_task_ids.json",
               {"slice": "retail_dev_clean", "benchmark": "tau2-bench-retail", "derived_from": "retail_dev_task_ids.json",
                "excluded": sorted(excluded), "task_ids": [t for t in dev if t not in excluded]})
    return {"rows": rows, "kappa": kappa, "exclusions": excl}


def read_json_ids(path) -> list[str]:
    import json
    data = json.loads(path.read_text())
    return data["task_ids"] if isinstance(data, dict) else data
