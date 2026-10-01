# Phase-D operational deviation: source-only technical rerun

Preregistered scientific revision: a77dee9ec70615b9e7d5edd6afac35f95ead78d5. This operational patch is a descendant commit; it does not rewrite or replace that registration. Scientific files, configs, source-selection rule, source split42 and training seeds101-105 remain byte-identical and are checked before recovery.

The original phase_d_20260930_v1_V1_105 run stopped after recorded epoch5. Its checkpoints contain weights and epoch, but omit optimizer, scheduler and RNG state. Exact continuation is unavailable. Checkpoint hashes captured during this recovery are preservation fingerprints, not a claim that a pre-interruption hash existed.

The approved retry is phase_d_20260930_v1_V1_105_retry-1: same V1 config, seed105 and registered source inputs, initialization at epoch0, no checkpoint loading. This is a technical rerun, NOT checkpoint resumption and NOT an additional selected seed. Only retry-1 is eligible for V1/105 in the final selection manifest. The original interrupted attempt is preserved and excluded from selection.

Fourteen completed runs (B0/B1 seeds101-105, V1 seeds101-104) retain every existing artifact. After metadata/config/registry/receipt/checkpoint/full-artifact hash verification, the coordinator skips them. Forty jobs are pending. Machine-readable state and immutable preservation hashes: revision/recovery/campaign_status.json. The old interrupted directory is never written; its interrupted status is external.

Operational behavior: separate source-only coordinator; append-only status snapshots and per-completed-run hash seals; OS file lock released by process death; exclusive final selection manifest and checksum. An incomplete retry is never overwritten or automatically resumed: coordinator stops and requires a separately authorized new attempt. Re-entering the coordinator continues pending jobs and skips verified completed jobs. It does not promise exact continuation of an interrupted optimizer.

Stage2 is a separate explicit command. Both its wrapper and run_experiment.py require all55 registered source selections and a matching immutable selection manifest. Mixed original/recovery code revisions are permitted only with identical pinned scientific implementation and inputs. No Stage2 command was invoked during this patch. No training was launched. Existing original outputs, legacy source, graphs, manuscript and datasets were not changed.


## Windows coordinator pre-spawn block

After recovery patch7f40806, valid Stage1 launch was rejected because Windows audit args were a serialized string with executable=None, while the hook required list/tuple. Retry-1 is still empty: classify this as pre_spawn_blocked, not an interrupted training attempt. Preserve both runtime status snapshots and all14 completed seals; do not allocate retry-2. Semantic executable/runner/stage/flag validation replaces the literal predicate. The next explicit coordinator launch reuses the empty planned retry-1. No scientific protocol change. Details: revision/recovery/windows_launch_fix/README.md.


## V2/101 pre-training logging compatibility failure

V1/105 retry-1 completed and is preserved. V2/101 failed during model initialization because Tee lacked isatty(), before any recorded epoch or checkpoint. Classification: pre_training_logging_compatibility_failure. The old V2 attempt remains immutable. Authorized V2/101 retry-1 starts epoch0 with identical configV2, seed101, split42 and source inputs; no checkpoint is loaded. Only stream compatibility and operational attempt routing change. An append-only attempt_extension.json preserves the original base-plan hash and old receipt provenance. No training started during the fix.


## V4 Stage-1 recovery (2026-10-01)

V4 Stage-1 implementation-bug deviation: source-only anomaly detection reproduced shared Boolean-mask storage mutation in IndexPutBackward0. Clone the mask inside V4 dropout before mutation; exact old/new encoder hashes and preserved25 complete/one failed V4 attempt are recorded in revision/recovery/v4_fix/implementation_deviation.json. Affected V4/G0/D0/H0/F0; M0 dropout disabled, V1-V3 untouched branches, B0/B1 separate. No completed reruns required. V4/101 retry-1 starts epoch0; failed attempt retained. Independent Tee lifecycle correction restores streams and detaches cached log sinks before closure. Transformers5.3.0/CLIPImageProcessorFast retained. No training/Stage2 or target access; zero diagnostic optimizer steps. See revision/recovery/v4_fix/README.md.


## Stage-2 output-isolation recovery (2026-10-01)

Stage-2 output-isolation deviation: original B0/101 source tree and eight incident additions retained unchanged. Two historical reports adopted after structural validation (57 unique records each; complete contributions; no recorded image failures); child exit remains unknown. No reevaluation. Six sealed source files independently copied to a read-only snapshot; original source manifest unchanged. Recovery manifest records exact source locations and a three-line pipeline output-routing transition, with unchanged scientific computation. New campaign: one adopted completion plus54 pending jobs. Original exact-tree guard unchanged. See revision/recovery/stage2_isolation/README.md.
