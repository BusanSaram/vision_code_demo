# Provenance of `drone_active_project`

This repository is the cleaned, actively maintained copy of the Raspberry Pi drone project. It was created on
2026-11-10 with a copy-first migration. The original project was never modified.

## Origin

| Item | Value |
|---|---|
| Original project (archive, untouched) | `/home/pi/imx500_smoketest_20261017` on the Pi (`dronepi`) |
| Original Git repository | one commit, `dad7fe11ebbf3132220144582806bb75ab1c0d06` on `main`: "Baseline: Pi control/vision code as of 2026-10-28 (STEP 5.11B-1)" |
| Code that was never committed in the original | `step19_stabilize/` (STABILIZE / RC override / ARMED tools), `step10e_uart/uart_step23_audit.py`, `step10e_uart/uart_step23_recheck.py`, `demo_followme/cdr/cdr_pi_conflicts.sh` |
| Migration records | `/home/pi/backups/migration_20261110_203617/` (on the Pi) |

## Preserved historical Git data

This repository starts a **fresh history**. The original history is kept, not rewritten:

- `/home/pi/backups/migration_20261110_203617/drone_active_project_git_dad7fe1/.git` holds the copied project's
  former `.git` directory. It was moved there unchanged: all 202 files are byte-identical, `git fsck --full` passes, and
  HEAD is `dad7fe1`.
- `/home/pi/backups/migration_20261110_203617/drone_active_project_git_dad7fe1/dad7fe1_all.bundle` is a bundle
  of all refs (sha256 `6c2ea6fbb0beb9b4636296f38ffad215221e92f6a156a5dc3c17194bc1657136`; `git bundle verify` OK).
- The original project's own `.git` is still in place, with HEAD `dad7fe1` and `git fsck --full` passing.

## Migration and cleanup history (2026-11-10)

| Phase | What happened |
|---|---|
| 0 | SHA-256 and metadata manifests of the original: 26,783 files, 7 symlinks, 2,776 directories (`orig_sha256.txt`, `orig_meta.tsv`) |
| 1-2 | Full `rsync -aH` copy to `/home/pi/drone_active_project`, checked against the manifests (all files identical; git fsck OK) |
| 3 | 64 files changed in the copy only: `Path.home()/"imx500_smoketest_20261017"` became `Path(__file__).resolve().parents[1]` in 7 scripts, plus 5 `demo_followme/cdr/*.sh` paths, 42 venv shebangs and 3 `activate*` scripts, and 7 comment/docstring lines. List: `phase3_changed_files.txt`; diffs: `phase3_proposed/`, `phase3b_comments/` |
| 4 | Offline baseline: 613 unit tests + 11 script checks, all passing, run under strace (no serial/GPIO access, UART tx 0) |
| 5 | 1,903 historical files (logs, camera captures, backups, superseded experiments) staged, audited, then permanently deleted (649,830,400 bytes). Lists: `phase5/stage_list.txt`, `phase5/keep_*.txt`. All of them still exist unchanged in the original project. |
| 6 | Fresh Git repository, reduced test fixture, allow-list `.gitignore`, documentation (this file) |

`follow_config.py` line 13 still mentions `~/imx500_smoketest_20261017/calibration/`. It is a docstring only, left
unchanged because `step10b_mavlink/test_mavlink_adapter.py` (`Step9Preserved`) pins the file's SHA-256.

## Restored utilities

These three were taken out of the cleanup set, copied unchanged and never executed. In each case the SHA-256 of the
staged copy, the file in the original project and the Phase 0 manifest are identical.

| Active path | Source path in the original project | SHA-256 |
|---|---|---|
| `step19_stabilize/phys_watch.py` | `step19_stabilize/backup_before_armed_session_20261030_182207/phys_watch.py` (previously used as `/tmp/phys_watch.py`) | `b445f636f2c09e9e26385701f0b9e1ab47ed94779b23c4d9010ee66f49ba4930` |
| `imx_pose_smoketest.py` | `imx_pose_smoketest.py` | `57383fb841909254f947a7b07fa97901710e6dcad6ff87ba3c1e4cf90c23a697` |
| `tools/distance_calibration.py` | `retired_calibration/distance_calibration.py` | `500f1efeb475e2b77dd7061f7598e6a45afd16a55689e33435de3d5e3ee32085` |

`phys_watch.py` is **not** a verified safety mechanism (see README). `tools/distance_calibration.py` is a library
module from the Step 9 experiment. Its hooks in `imx_pose_tracking.py` were removed in Step 9, and its test
(`retired_calibration/test_follow_calibration.py`) was not restored.

## Test fixtures

| Path | Size | SHA-256 | Used by |
|---|---|---|---|
| `step21_live_20261028_165412/follow_shadow.jsonl` | 988,605 B | `8eaf2efe6f4a10c896041348dcc1a2023d6dfaa834f805b85b559b54c2480d18` | `step19_stabilize/test_rc_override_uart.py`, `test_mavlink_monitor.py` |
| `step10e_uart/step23_recheck2_20261028_173304/rx_after.bin` | 2,518 B | `195f66f76e680e052b6a8177aac5a1a63be39010d07d33dfd7c32421ee7c1351` | `step19_stabilize/test_stabilize_uart_bridge.py` (real STM32 bytes) |
| `step17_guided_bridge/live17c_20261027_175344/follow_shadow.jsonl` | 71,111 B (**reduced**) | `cb69cfe536aa6167638fa24ebca66474160a7795d460d7db267b7416c3798b19` | `step19_stabilize/test_stabilize_override.py::test_replay_of_real_recorded_ai_output` |

The two unchanged fixtures are byte-identical to the original project's files.

### Reduced fixture

- **Full original file:** `step17_guided_bridge/live17c_20261027_175344/follow_shadow.jsonl` in the original project.
  It is 24,764,088 bytes with sha256 `801c533663b8c709e61061331ce13823823db1d839b2f7a642f0d5e0ed312d7a`, and has
  49,425 newline-terminated lines: 1 `meta` record and 49,424 `new` records. These are followed by an unterminated
  2,012-byte run of NUL bytes, most likely from the recording being cut off on 2026-10-27. An extra copy is at
  `/home/pi/backups/migration_20261110_203617/phase6/fixture_full_backup.jsonl`.
- **What the test consumes:** the test keeps lines that start with `{"type":"new"`, then keeps records with
  `ctl.state` in (`ACTIVE`, `HOLD_DISTANCE`) and `ctl.stage == "control"`. It uses `moving[0]` and `moving[:600]`.
  The full file contains exactly **64** such records.
- **Extraction rule:** keep line 1 (`meta`), plus every line that starts with `{"type":"new"` and meets the condition
  above. Lines are copied byte-for-byte in their original order. The result is 65 lines: original lines 1 and
  1457-2244. Script: `phase6/extract_fixture.py` (sha256 `5009d90a…`); line index: `phase6/reduced_fixture_index.tsv`.
- **Independent verification** (`phase6/verify_fixture.py`, sha256 `905dc7d2…`) checked three things:
  1. Every reduced line is byte-identical to the original line at the recorded line number, in strictly increasing
     order.
  2. The test's own selection code, copied verbatim, returns identical record lists from the full and the reduced
     file (64 records each).
  3. The reduced file contains nothing beyond the `meta` line and those 64 records.

  Neither the test code nor its acceptance thresholds were changed.

## 2026-11-18: removal of non-GUIDED code

The team decided to use GUIDED mode only. Removed with `git rm` (still in commit `2c9b718`): `step19_stabilize/`
(22 files), `step21_live_20261028_165412/follow_shadow.jsonl`, `step10e_uart/` (8 tools and
`step23_recheck2_*/rx_after.bin`) and `tools/distance_calibration.py`. The tables above are the 2026-11-10 record and
are left unchanged. An import-graph check from the kept code (vision/follow, `step17_guided_bridge/`,
`demo_followme/`, `windows_src/`) reached none of the removed files. Offline tests before: 613 + 11 checks;
after: 421 (613 - 192 step19) + 11 checks, 0 failures. `step17_guided_bridge/live17c_*/follow_shadow.jsonl` is kept
as a record, but no remaining test reads it.

## 2026-11-27: git repair and folder reorganisation

**Git repair.** A power cut right after the 2026-11-23 T-pose commit left four empty object files (commit `2a99ab4`
and its tree/blobs), so `git log/status` failed. The working files were intact. Backup:
`/home/pi/backups/git_repair_20261127/` (`.git` tar, the 8 changed files, the empty objects, the old index).
`main` was reset to `883d9f2` (= GitHub), the index rebuilt, and the changes re-committed as `bfdc6bd` (T-pose
thresholds) and `644e723` (2026-11-24 flight tuning). `test_guided_bridge.py` and `replay_bridge.py` had been saved
with LF instead of their original CRLF; CRLF was restored first so the commits show only the real 2-4 line changes.

**Reorganisation** (commit `8406257`, tag `pre-reorg-20261127` = `644e723`, backup
`/home/pi/backups/reorg_20261127/`). `git mv` plus path fixes only (sys.path lists, `PROJECT` paths, service and
shell paths, source paths read by tests); no logic, parameter or threshold change. The Step9Preserved SHA pins of
`vision/imx_pose_tracking.py` and `tests/vision/test_pi_follow.py` were updated for their path lines. Offline tests
were identical before and after (37 + 10 + 216 + 64 + 5 + 48 + 29 + 25 = 434, onboard selection ALL PASS).

| Old path | New path |
|---|---|
| `imx_pose_tracking.py`, `follow_config.py`, `pi_follow_controller.py`, `no_person_landing.py` | `vision/` |
| `windows_src/` | `vision/core/` |
| `step17_guided_bridge/` (bridge, supervisor, lock, telemetry, live view, sim, shell scripts) | `bridge/` |
| `step10b_mavlink/*.py` (non-test), `step10c2_mavlink/uplink_filter.py`, `step10_tests/shadow_bridge/shadow_bridge.py`, `step14b_uart_shadow/uart_reconnect.py` | `bridge/mavlink/` |
| `test_pi_follow.py`, `test_no_person_landing.py`, `test_onboard_selection.py`, `win_test_root/tests/*` | `tests/vision/` |
| `step10b_mavlink/test_*.py`, `step10_tests/shadow_bridge/test_shadow_bridge.py`, `step17_guided_bridge/test_guided_bridge.py` | `tests/bridge/` |
| `step17_guided_bridge/live17c_20261027_175344/` | `tests/fixtures/live17c_20261027_175344/` |
| `demo_followme/` | `archive/demo_followme/` |
| `step14b_uart_shadow/` (shadow bridge, `fc_tx_lock`, `ekf_stream_request`, its test) | `archive/uart_shadow/` |
| `step10_tests/shadow_bridge/replay_bridge.py`, `live_bridge.py` | `archive/shadow_tools/` |
| `step17_guided_bridge/sitl_scenarios.py` | `archive/sitl/` |
| `imx_pose_smoketest.py`, `calibration/` | `archive/` |
| `step10b_mavlink/pip_freeze_*.txt` | `docs/env/` |
| `win_test_root/src` (symlink) | removed (tests point at `vision/core/`) |

The sections above keep the old paths as they were at the time.
