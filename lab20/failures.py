"""Block 3.3 — 5-bucket MECE failure breakdown of the dev-baseline run.

Every FAILED trial (final attempt status 'fail' or 'error') gets exactly ONE bucket: the first rule that fires.

  5a Harness / Infra Error        status == 'error' OR termination_reason in {'infra_error', 'max_turns'}
  4 Simulator / Ambiguity Breakdown   audit.sim_drift_evidence(...) fires OR audit.has_uncertainty(...)
  2 Tool Schema / Arg Error       a WRITE tool call returned "Error: ..." and no LATER call to the same tool name
                                  succeeded (the agent never recovered)
  1 Policy / Reasoning Violation  replaying the successful write calls in order on a fresh env, at least one
                                  violates policy_rules.check_action (evaluated on the DB *before* that call)
  5b Harness / Infra Error        some TOOL message contains "[truncated by harness]" AND the trajectory has no
                                  successful write call (the agent never saw the data it needed)
  3 Context / State Tracking Loss  the agent performed FEWER successful write calls than the golden answer has,
                                  or wrote to an order that no golden action touches
  Other                           none of the above (should stay < 15 %)

Evaluation order: 5a -> 4 -> 2 -> 1 -> 5b -> 3 -> Other (MECE by construction).
"""
from __future__ import annotations

from collections import Counter

from benchmarks.tau2_bench_lite import RetailEnv, WRITE_TOOLS, load_fresh_db

from . import audit
from .common import FAILURE_BUCKETS, OTHER_BUCKET, tool_calls_with_results, tool_messages
from .ofat import final_attempts
from .policy_rules import check_action

TRUNC = "[truncated by harness]"


def classify_failure(rec: dict, task: dict, rules: dict, fresh_db: dict | None = None) -> tuple[str, str]:
    """Return (bucket, evidence) for ONE failed final attempt."""
    fresh_db = fresh_db or load_fresh_db()
    calls = tool_calls_with_results(rec)
    good_writes = audit.successful_write_calls(rec)
    # TODO(Block 3.8 – failure rules: infra & simulator): rules 5a and 4
    if rec.get("status") == "error" or rec.get("termination_reason") in {"infra_error", "max_turns"}:
        return FAILURE_BUCKETS[4], f"status={rec.get('status')} termination={rec.get('termination_reason')}"
    if audit.sim_drift_evidence(rec, task, fresh_db, rules) or audit.has_uncertainty(rec, rules):
        ev = audit.sim_drift_evidence(rec, task, fresh_db, rules) or "uncertainty marker in user message"
        return FAILURE_BUCKETS[3], ev

    # TODO(Block 3.9 – failure rule: tool error): rule 2 (unrecovered tool error)
    for i, (tc, result) in enumerate(calls):
        name = tc.get("name")
        if name in WRITE_TOOLS and str(result).startswith("Error:"):
            later_ok = any(
                calls[j][0].get("name") == name and not str(calls[j][1]).startswith("Error:")
                for j in range(i + 1, len(calls))
            )
            if not later_ok:
                return FAILURE_BUCKETS[1], f"unrecovered tool error on {name}: {str(result)[:120]}"

    # TODO(Block 3.10 – failure rule: policy): rule 1 (replay, check before applying each write)
    env = RetailEnv()
    for tc in good_writes:
        name, args = tc["name"], tc.get("arguments") or {}
        viol = check_action(env.db, name, args)
        if viol:
            return FAILURE_BUCKETS[0], f"policy violation {viol} on {name}"
        env.call(name, args)

    # TODO(Block 3.11 – failure rules: truncation & state): rule 5b, rule 3, else Other
    if any(TRUNC in (m.get("content") or "") for m in tool_messages(rec)) and not good_writes:
        return FAILURE_BUCKETS[4], "truncated by harness with no successful write"

    golden = task.get("golden_actions") or []
    golden_oids = {
        (a.get("arguments") or {}).get("order_id")
        for a in golden
        if (a.get("arguments") or {}).get("order_id")
    }
    write_oids = {(tc.get("arguments") or {}).get("order_id") for tc in good_writes}
    if len(good_writes) < len(golden) or (write_oids - golden_oids - {None}):
        return FAILURE_BUCKETS[2], (
            f"state tracking: successful_writes={len(good_writes)} golden={len(golden)} "
            f"extra_oids={sorted(o for o in (write_oids - golden_oids) if o)}"
        )
    return OTHER_BUCKET, "no MECE rule matched"


def failure_breakdown(records: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """One row per failed trial, sorted by (task_id, trial): task_id, trial, attempt, status, bucket, evidence."""
    fresh = load_fresh_db()
    rows = []
    for (tid, trial), r in sorted(final_attempts(records).items()):
        if r["status"] == "pass":
            continue
        bucket, ev = classify_failure(r, tasks[tid], rules, fresh)
        rows.append({"task_id": tid, "trial": trial, "attempt": r["attempt"], "status": r["status"],
                     "bucket": bucket, "evidence": ev})
    return rows


def prioritise(rows: list[dict], leverage: dict[str, float]) -> list[dict]:
    """Frequency x Fix-Leverage matrix. One row per bucket in FAILURE_BUCKETS + [OTHER_BUCKET] with keys
    bucket, count, share (= count / total failures, round 4), leverage, priority_score (= share * leverage,
    round 4), rank (1 = highest score; ties broken by higher count, then bucket name). Sorted by rank."""
    # TODO(Block 3.12 – prioritisation): Frequency x Fix-Leverage ranking
    counts = Counter(r["bucket"] for r in rows)
    total = sum(counts.values()) or 1
    items = []
    for bucket in FAILURE_BUCKETS + [OTHER_BUCKET]:
        count = counts.get(bucket, 0)
        share = round(count / total, 4)
        lev = float(leverage.get(bucket, 0.0))
        items.append({
            "bucket": bucket,
            "count": count,
            "share": share,
            "leverage": lev,
            "priority_score": round(share * lev, 4),
        })
    items.sort(key=lambda x: (-x["priority_score"], -x["count"], x["bucket"]))
    for i, row in enumerate(items, start=1):
        row["rank"] = i
    return items
