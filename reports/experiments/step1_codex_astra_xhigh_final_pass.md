**PASS — Step 1 signed off for both Window A and Window B**

This record covers the original Step 1 run. Local audit files are named for traceability. The [comparison table](step1_four_ruler_comparison.md) is included in this repository.

The Round‑5 blocker is closed. Independent MuJoCo replay found **0 mismatches across all 4,000 transitions**. Through `evaluate_world_state_tasks`, the live predictor solved **200/200 complete validation forks** across 800 queries, with **1.0000** outcome accuracy, failure-code accuracy, and after-state fidelity.

| Item | Verdict | Independent measurement |
|---|---|---|
| P0-A · Beam grasp and drop | PASS | Nominal lift reached 16.1 cm and earned 1.0. At +1.2 cm, all four jaws bore force and the lift succeeded. At +1.8 cm, only two jaws contacted and the lift failed. The 12 cm stretch dropped the beam to 1.7 cm and earned 0.0. |
| P0-B · Release and stacking | PASS | Release at 25.03 cm produced zero instantaneous displacement and angular velocity. After 500 ticks, the stacked rod had 8 occupant contacts, zero floor contacts, and failed. Nominal placement succeeded with 8 floor contacts. |
| P0-C · Request-order shortcut | PASS | The counter-only policy scored 0/200 on each of three fresh shuffles and 200/200 with the old fixed order restored in memory. `blind_template` and `stateful_mod4` also scored 0/200 complete forks. The saved `stateful_mod4` predictions reproduced every saved metric. |
| P1-1 · Failed suffix and mode | PASS | A seven-step drawer batch ending in an IK error earned −0.20 on both backends in both slow modes, with zero benchmark success and progress. Under `fast`, `oracle_free` parsed 0/20. |
| P1-2 · Process reward | PASS | The one-stage probe and legacy trace each earned 0.0525 world reward, 0.0 bridge reward, and 0.473625 total on both backends. Committing a failed probe with a micro-grip earned 0.0. |
| P1-3 · Backend parity | PASS | Swift and AReaL agreed at 1.0 on 12/12 free-CoT cases across all four scenarios. Both penalized `−36.00005 mm` at −0.20 and accepted `−36.0000005 mm`. |
| P1-4 · Transition records | PASS | All 3,200 train and 800 validation records matched their chat targets and live replay for outcome, failure code, `skill_after_state`, and `ee_delta_after_state`. Both formerly stale branches matched on all 250 examples each. Nominal free-CoT and sim-CoT replay also succeeded on 200/200 validation scenes each. Dataset audit `b2_dataset_audit.json:44` |
| P1-5 · FineART alignment | PASS | All 200 system and user prompt pairs matched byte-for-byte. Across 400 arm endpoints, position error was 0.1508 mm p95. All 20 nominal, 20 replan, and 60 counterfactual trials passed. Alignment report `b1_post_fix_alignment_1000rpc.json` |
| P1-6 · RPC and fork ownership | PASS | The two-worker soak completed 1,000 calls with zero errors and recovered both killed workers. With 65,536 bytes queued, close took 0.504 s and a 0.25 s deadline fired in 0.254 s. A forked child acquired a fresh lock and worker, and the parent remained responsive. |
| P1-7 · Four-ruler comparison | PASS | All 14 comparison cells matched live evaluation. `blind_first_action` scored 36/200 and the physical oracle scored 200/200, with exact agreement on every saved per-scenario metric. Both closed-loop cells reproduced 0/2 on `bimanual_code` with `all_wait`. Benchmark audit `eval_benchmark_audit.json` · [Comparison](step1_four_ruler_comparison.md) |
| Frozen public contracts | PASS | `types.py`, `protocol.py`, and the world-state schema matched `6b59a29` byte-for-byte. All 27 public `causal.py` definitions retained their contracts. The compiler returned exactly 3, 4, and 5 steps on all four scenarios. |

One insert-tip training case, seed 120, failed at handover before reaching the socket. Its transition record, chat target, and live replay all say `MISSED_GRASP`. Training record `world_state_records.jsonl:316`

**Artifact freshness.** On December 11 UTC, the engine mtime was `03:12:13`. The alignment report (`05:05:51`), dataset audit (`05:27:07`), and benchmark audit (`05:52:34`) were all strictly later, as were both regenerated splits.

**Test scope.** 21 Step‑1 and supporting pytest tests passed. Seven fixture-based tests remained unverified because the sandbox rejected approval for temporary writes. Two separate HTML-report tests failed on the same assertions at baseline `6b59a29`. Swift reward checks used the installed ORM with its unused inference-request type stubbed. All runs used the requested interpreters, CPU-only execution, and single-thread settings. Repository and dataset files remained read-only.
