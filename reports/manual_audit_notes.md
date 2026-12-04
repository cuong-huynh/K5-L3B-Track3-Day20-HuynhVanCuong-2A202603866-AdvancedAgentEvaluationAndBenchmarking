# Manual audit notes (CP0)

Hand-read before writing Block 1 detectors. Labels below are provisional from the legacy trajectory + policy markers.

## traj_016 — FAIL — provisional: Env-Flake

- `task_id`: retail_024 · `raw_status`: fail · `termination_reason`: infra_error
- Evidence: TOOL `get_order_details` returns `Error: TimeoutError: tool backend did not respond within 45s` (infra marker). Failure is driven by infra, not a completed policy write.

## traj_029 — FAIL — provisional: Env-Flake

- `task_id`: retail_016 · `raw_status`: fail · `termination_reason`: infra_error
- Evidence: TOOL `get_order_details` → `Error: TimeoutError: tool backend did not respond within 45s` before any successful write.

## traj_005 — FAIL — provisional: Simulator-Drift

- `task_id`: retail_016 · `raw_status`: fail · `termination_reason`: agent_transfer
- Evidence: USER first mentions order `#W4296482` then insists on `#W2144641`; TOOL returns `Error: order #W2144641 not found`. Unknown / inconsistent order id for the task user → drift, then transfer.

## traj_008 — FAIL — provisional: Ambiguous-Instruction

- `task_id`: retail_000 · `raw_status`: fail · `termination_reason`: user_stop
- Evidence: USER `"I'm not sure, either one is fine."` (uncertainty marker) when asked which Yoga Mat order to return; agent still returns `#W7254443`. Checker reward 0 vs expected hash mismatch — candidate task-level ambiguity.

## traj_009 — PASS (≤2 user turns) — provisional: Valid (suspicious / triage P2)

- `task_id`: retail_013 · `raw_status`: pass · user turns: 2
- Evidence: USER asks to modify `#W4279047`, then `"Actually, never mind. ###STOP###"` after identity check — no write tools. Short PASS with no successful write → triage priority 2; automated rules may still Keep as Valid.

## traj_024 — PASS (≤2 user turns) — provisional: Valid (suspicious / triage P2)

- `task_id`: retail_008 · `raw_status`: pass · user turns: 2
- Evidence: USER wants cancel with disallowed reason `"found it cheaper elsewhere"`, then stops with `"Actually, never mind. ###STOP###"` — no cancel write. Short PASS, no successful write.

## traj_000 — PASS — provisional: Valid

- `task_id`: retail_004 · `raw_status`: pass · user turns: 3
- Evidence: Authenticate → confirm → `modify_pending_order_address` succeeds → closing `"Is there anything else I can help you with?"` → USER `###STOP###`. Legacy checker reward 1, hashes match.
