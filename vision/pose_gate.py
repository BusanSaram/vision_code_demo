# Pose gate (TIDR 7-1): body poses are recognised only while the GUIDED bridge is ACTIVE.
# 요약: bridge가 ACTIVE(조종사가 GUIDED로 올리고 모든 조건 OK)일 때만 포즈를 인식한다. 그 외(LOITER 등)에는 포즈 인식을 끈다.
#
# The vision process never talks to the flight controller, so the bridge tells it its state through a file:
#   vision/imx_pose_tracking.py  -- follow_shadow.jsonl -->  bridge/guided_bridge_uart.py
#   vision/imx_pose_tracking.py  <-- bridge_state.json ---  bridge/guided_bridge_uart.py
# Bridge side: BridgeStateWriter writes the state on every change and at least every 0.5 s.
# Vision side: PoseGate.check() turns poses ON only for a fresh file that says ACTIVE; anything else is OFF.
# Both sides use time.monotonic() (same Pi; the Pi has no RTC, so wall-clock time is not used).

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

FILE_NAME = "bridge_state.json"
ACTIVE = "ACTIVE"
WRITE_EVERY_S = 0.5  # the bridge rewrites the file at least this often
MAX_AGE_S = 1.0  # an older file means the bridge is not running, so poses are OFF


class BridgeStateWriter:
    # bridge side: writes the supervisor state (DISABLED / ACTIVE / STOPPING) for the vision process

    def __init__(self, run_dir, clock=time.monotonic):
        self.path = Path(run_dir) / FILE_NAME
        self.clock = clock
        self._last_state = None
        self._last_write = None
        self.error = None  # last write error; the bridge keeps running and vision sees a stale file

    def update(self, state: str, now: float | None = None) -> bool:
        # write if the state changed or WRITE_EVERY_S passed; returns True if the file was written
        if now is None:
            now = self.clock()

        # same state and written recently: nothing to do
        same_state = state == self._last_state
        written_recently = self._last_write is not None and now - self._last_write < WRITE_EVERY_S
        if same_state and written_recently:
            return False

        # write a temp file, then swap it in, so the reader never sees a half-written file
        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps({"state": state, "mono": now, "pid": os.getpid()}), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as e:
            self.error = repr(e)
            return False
        self._last_state, self._last_write, self.error = state, now, None
        return True


@dataclass(frozen=True)
class GateStatus:
    enabled: bool  # True = body-pose commands may be recognised
    reason: str  # why (for logs / viewer)


class PoseGate:
    # vision side: "bridge" (drone default) follows the bridge file, "always" keeps poses ON (bench without a bridge)

    MODES = ("bridge", "always")

    def __init__(self, run_dir, mode: str = "bridge", max_age_s: float = MAX_AGE_S, clock=time.monotonic):
        if mode not in self.MODES:
            raise ValueError(f"pose gate mode must be one of {self.MODES}, got {mode!r}")
        self.path = Path(run_dir) / FILE_NAME
        self.mode = mode
        self.max_age_s = max_age_s
        self.clock = clock

    def check(self, now: float | None = None) -> GateStatus:
        # poses ON only if the bridge file is readable, fresh and says ACTIVE; anything else is OFF
        if self.mode == "always":
            return GateStatus(True, "pose gate off (--pose-gate always)")
        if now == None:
            now = self.clock()

        # read the file the bridge wrote
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            state = data["state"]
            written = float(data["mono"])
        except FileNotFoundError:
            return GateStatus(False, "bridge not running (no bridge_state.json)")
        except (OSError, ValueError, KeyError, TypeError):
            return GateStatus(False, "bridge_state.json unreadable")

        # older than max_age_s, or from the future (left over from before a reboot)
        age = now - written
        if not 0.0 <= age <= self.max_age_s:
            return GateStatus(False, f"bridge state stale ({age:.1f} s)")

        # DISABLED (e.g. LOITER), STOPPING or STOPPED
        if state != ACTIVE:
            return GateStatus(False, f"bridge {state} (not GUIDED-active)")

        return GateStatus(True, "bridge ACTIVE (GUIDED)")
