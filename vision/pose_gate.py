# TIDR 12-6 (layer 2): body poses are recognised only while the bridge is ACTIVE (pilot switched to GUIDED).
# The bridge writes track_run/bridge_state.json; vision reads it.

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

FILE_NAME = "bridge_state.json"
ACTIVE = "ACTIVE"
# Bridge writes its state at least every 0.5 s; vision trusts the file only if it is at most 1.0 s old.
WRITE_EVERY_S = 0.5  # bridge writes its state at least every 0.5 s
MAX_AGE_S = 1.0  # older than 1.0 s = bridge not alive -> poses OFF


# Used by: bridge/guided_bridge_uart.py (state_file.update(br.state) after every tick).
class BridgeStateWriter:
    def __init__(self, run_dir, clock=time.monotonic):
        self.path = Path(run_dir) / FILE_NAME
        self.clock = clock
        self._last_state = None
        self._last_write = None
        self.error = None

    def update(self, state: str, now: float | None = None) -> bool:
        if now is None:
            now = self.clock()

        same_state = state == self._last_state
        written_recently = self._last_write is not None and now - self._last_write < WRITE_EVERY_S
        if same_state and written_recently:
            return False

        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps({"state": state, "mono": now, "pid": os.getpid()}), encoding="utf-8")  # write state + time
            os.replace(tmp, self.path)
        except OSError as e:
            self.error = repr(e)
            return False
        self._last_state, self._last_write, self.error = state, now, None
        return True


@dataclass(frozen=True)
class GateStatus:
    enabled: bool
    reason: str


# Used by: vision/imx_pose_tracking.py -> pose_gate_step() -> poses_enabled for pipeline.update_new().
class PoseGate:
    MODES = ("bridge", "always")

    def __init__(self, run_dir, mode: str = "bridge", max_age_s: float = MAX_AGE_S, clock=time.monotonic):
        if mode not in self.MODES:
            raise ValueError(f"pose gate mode must be one of {self.MODES}, got {mode!r}")
        self.path = Path(run_dir) / FILE_NAME
        self.mode = mode
        self.max_age_s = max_age_s
        self.clock = clock

    # Poses ON only if the file exists, is fresh and says ACTIVE; anything else -> OFF (fail closed).
    # --pose-gate always (bench mode for lab pose tests) skips this; switch back before flying.
    def check(self, now: float | None = None) -> GateStatus:
        if self.mode == "always":  # bench mode for lab pose tests
            return GateStatus(True, "pose gate off (--pose-gate always)")
        if now == None:
            now = self.clock()

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            state = data["state"]
            written = float(data["mono"])
        except FileNotFoundError:
            return GateStatus(False, "bridge not running (no bridge_state.json)")  # no file -> OFF
        except (OSError, ValueError, KeyError, TypeError):
            return GateStatus(False, "bridge_state.json unreadable")

        age = now - written
        if not 0.0 <= age <= self.max_age_s:
            return GateStatus(False, f"bridge state stale ({age:.1f} s)")  # old file -> OFF

        if state != ACTIVE:
            return GateStatus(False, f"bridge {state} (not GUIDED-active)")  # not ACTIVE (e.g. LOITER) -> OFF

        return GateStatus(True, "bridge ACTIVE (GUIDED)")  # only case with poses ON
