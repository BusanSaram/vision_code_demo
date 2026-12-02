"""Vision program (drone-vision service): camera -> person -> pose command -> target -> follow command.
요약: 카메라로 사람을 찾고 따라갈 사람을 고른 뒤, "앞으로 몇 m/s, 몇 도/s로 돌아라"를 계산해 파일에 적는 메인 프로그램.

Role
    Entry point of the vision side. It never talks to the flight controller: it only writes follow commands to
    <out>/follow_shadow.jsonl, one JSON record per line. The GUIDED bridge (bridge/guided_bridge_uart.py) is a
    separate process that reads that file and decides whether to send anything to the drone.
    ("shadow" in names and log lines is historical: this process computes commands but never sends them itself.)

Data flow, once per NEW IMX500 result (a result is "new" when the output tensor changes; see the md5 check in main)
    IMX500 sensor runs YOLOv8n-Pose (model/pack/network.rpk) -> boxes, scores, 17 keypoints per person
    -> parse() / to_frame()               keep score > CONF, convert 640x640 model pixels to frame pixels
    -> PoseDetections.from_arrays()       core/pose_detections.py
    -> ImxTrackingPipeline.update_new()   core/imx500_tracking_pipeline.py, which runs in order:
           PersonTracker (BoT-SORT track IDs) -> TrackValidator (CANDIDATE / CONFIRMED)
           -> classify_pose (ONE_ARM_UP / T_POSE / DOUBLE_BICEPS) -> TrackPoseStabilizers (pose must be held)
           -> TargetSelector (SEARCHING / FOLLOWING / LAND_REQUESTED)
    -> NoPersonLandingTimer.observe()     no_person_landing.py (only with --no-person-land on)
    -> follow_output()                    PiFollowController (pi_follow_controller.py) with PI_FOLLOW_PARAMS
                                          (follow_config.py) -> forward m/s, yaw deg/s, hold, land
    -> follow_shadow.jsonl                written by ShadowFollower (core/follow_shadow.py)
On frames without a new result: ImxTrackingPipeline.check_stall() expires tracks if results stop, and the
controller's command_at() keeps the written command up to date (it times out to zero).

Also written: <out>/updates.jsonl (one line per new result: tracks, poses, selection, follow) and a STATUS log
line every STATUS_EVERY_S seconds. Optional PC viewer on TCP 5001 (ViewerLink); it can never block processing.

Time base: SensorTimestamp of the frame each new result arrived with (Pi monotonic clock, seconds).
Pose gate (TIDR 7-1, vision/pose_gate.py): body poses are recognised only while the GUIDED bridge reports ACTIVE
in <out>/bridge_state.json (the pilot switched to GUIDED and every precondition holds). Otherwise (LOITER, bridge
DISABLED / STOPPING / not running / file stale) pose recognition is OFF and the no-person timer does not run. Every
change ON <-> OFF resets the session (target released, back to SEARCHING). --pose-gate always: poses always ON
(bench / CDR demo without a bridge).

Development helpers: `kill -USR1 <pid>` or the viewer "r" key resets the selection (back to SEARCHING).
Stop: Ctrl+C or SIGTERM (the camera is released cleanly).
"""

import argparse
import collections
import hashlib
import json
import os
import queue
import signal
import socket
import struct
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent  # ~/drone_active_project: .ultra_cfg/, model/ and track_run/ stay at the project root
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT / ".ultra_cfg"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "core"))

import numpy as np  # noqa: E402
import simplejpeg  # noqa: E402
from picamera2 import Picamera2  # noqa: E402
from picamera2.devices import IMX500  # noqa: E402

from coco_pose_recognizer import POSE_TO_COMMAND  # noqa: E402
from follow_config import PI_FOLLOW_PARAMS, display_params  # noqa: E402  (Pi-only)
from follow_shadow import JsonlWriter, ShadowFollower, command_record  # noqa: E402
from pi_follow_controller import PiFollowController  # noqa: E402  (Pi-only)
from pose_gate import PoseGate  # noqa: E402  (Pi-only: poses only while the GUIDED bridge is ACTIVE)
from imx500_tracking_pipeline import ImxTrackingPipeline  # noqa: E402
from no_person_landing import NoPersonLandingTimer, PiTargetSelector  # noqa: E402  (Pi-only, next to this file)
from pose_detections import PoseDetections  # noqa: E402
from track_validator import CONFIRMATION_TIME, LOST_GRACE_TIME  # noqa: E402

CONF = 0.25  # Pi-side detection filter (score > CONF, strict, as Ultralytics on Windows)
IMX500_NEW_TRACK_THRESH = 0.60  # IMX500-only; the Windows value is imx500_tracking_pipeline.NEW_TRACK_THRESH = 0.8
INPUT = 640.0
STATUS_EVERY_S = 5.0


# ---------- IMX500 output -> frame coordinates ----------

def parse(outputs):
    """IMX500 output tensors -> (boxes (N, 4), scores (N,), keypoints (N, 17, 3)) for people with score > CONF.
    Coordinates are still in model input pixels (INPUT x INPUT); to_frame() converts them."""
    boxes, scores, _labels, kpts = (np.asarray(o) for o in outputs[:4])
    keep = np.flatnonzero(scores > CONF)
    return boxes[keep], scores[keep], kpts[keep].reshape(-1, 17, 3)


def to_frame(boxes, kpts, roi):
    """Default inference ROI = full sensor (stretch); linear per axis into the main stream via get_roi_scaled()."""
    rx, ry, rw, rh = roi
    b = boxes.astype(np.float32).copy()
    b[:, [0, 2]] = rx + b[:, [0, 2]] / INPUT * rw
    b[:, [1, 3]] = ry + b[:, [1, 3]] / INPUT * rh
    k = kpts.astype(np.float32).copy()
    k[..., 0] = rx + k[..., 0] / INPUT * rw
    k[..., 1] = ry + k[..., 1] / INPUT * rh
    return b, k


# ---------- optional viewer link ----------

class ViewerLink:
    """Accepts one viewer at a time on TCP 5001 (reconnects allowed). send_latest() never blocks the caller."""

    def __init__(self, port=5001, log=print, on_reset=None):
        self.log = log
        self.on_reset = on_reset  # DEV ONLY: viewer "r" key -> RESET request; the Pi performs the reset
        self.slot: queue.Queue = queue.Queue(maxsize=1)
        self.conn = None
        self.connected = threading.Event()
        self.sent = 0
        self.connects = 0
        srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", port)); srv.listen(1)
        self.srv = srv
        threading.Thread(target=self._accept, daemon=True, name="viewer-accept").start()
        threading.Thread(target=self._send_loop, daemon=True, name="viewer-send").start()

    def _accept(self):
        while True:
            conn, addr = self.srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            old, self.conn = self.conn, conn
            if old is not None:
                old.close()
            self.connects += 1
            self.connected.set()
            self.log(f"VIEWER CONNECTED from {addr} (connection #{self.connects})")
            threading.Thread(target=self._read_requests, args=(conn,), daemon=True, name="viewer-requests").start()

    def _read_requests(self, conn):
        """Only request accepted from the viewer: b"RESET\\n" (dev session reset). Anything else is ignored."""
        buf = b""
        while True:
            try:
                chunk = conn.recv(64)
            except OSError:
                return
            if not chunk:
                return
            buf = (buf + chunk)[-256:]
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.strip() == b"RESET" and self.on_reset is not None:
                    self.on_reset()

    def send_latest(self, frame, meta):
        if not self.connected.is_set():
            return
        try:
            self.slot.get_nowait()  # drop the stale one: latest wins
        except queue.Empty:
            pass
        self.slot.put_nowait((frame, meta))

    def _send_loop(self):
        while True:
            frame, meta = self.slot.get()
            conn = self.conn
            if conn is None:
                continue
            try:
                jpeg = simplejpeg.encode_jpeg(frame, quality=80, colorspace="BGR")
                m = json.dumps(meta).encode()
                conn.sendall(struct.pack("!II", len(m), len(jpeg)) + m + jpeg)
                self.sent += 1
            except OSError as e:
                self.log(f"VIEWER DISCONNECTED ({e.__class__.__name__}); onboard processing continues")
                self.connected.clear()
                if self.conn is conn:
                    self.conn = None
                conn.close()


# ---------- helpers ----------

def pick_clock(sensor_ns):
    """Which CLOCK_* the SensorTimestamp uses (for capture->processed lag only, never for decisions)."""
    best = min((abs(time.clock_gettime_ns(c) - sensor_ns), c) for c in (time.CLOCK_BOOTTIME, time.CLOCK_MONOTONIC))
    return best[1]


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def pct(values, q):
    return round(float(np.percentile(values, q)), 2) if len(values) else None


def create_pi_shadow(log_path, max_mb, frame_size, metadata, params=PI_FOLLOW_PARAMS):
    """ShadowFollower = controller + JSONL writer. It writes follow_shadow.jsonl, the file the GUIDED bridge reads.
    Its default controller is replaced by PiFollowController (the controller actually used on the drone)."""
    shadow = ShadowFollower(JsonlWriter(log_path, max_bytes=int(max_mb * 1024 * 1024)), frame_size[0], frame_size[1],
                            params=params, metadata={**metadata, "controller": "PiFollowController"})
    shadow.controller = PiFollowController(params)
    return shadow


def follow_output(pipeline, shadow, now_proc, new):
    """Follow command for this frame as a command_record dict (also written to follow_shadow.jsonl).
    new=True: once per fresh result (FollowController.update); False: other frames (command_at: the last command,
    forced to zero once it is too old)."""
    if not shadow.enabled:
        return {"state": "SHADOW_DISABLED", "stage": "shadow", "reason": str(shadow.error), "fwd": 0.0,
                "yaw": 0.0, "hold": True, "land": False, "target_id": None}
    cmd = shadow.on_new_result(pipeline, now_proc) if new else shadow.on_tick(now_proc)
    cmd = cmd or shadow.last_command
    return None if cmd is None else command_record(cmd, shadow.controller)


def selection_meta(result, status):
    sel = result.selection if result is not None else None
    return {
        "selection": None if sel is None else {
            "state": sel.state.value, "target_id": sel.target_id,
            "event": None if sel.event is None else sel.event.value, "event_track_ids": list(sel.event_track_ids)},
        "target_status": {"state": status.state.value, "target_id": status.target_id,
                          "bbox": None if status.bbox is None else list(status.bbox), "age": status.age,
                          "usable": status.usable, "reason": status.reason},
    }


def pose_gate_step(pose_gate, prev, pipeline, no_person, log):
    # called once per new AI result, before update_new(); returns (gate status, changed)
    # any ON <-> OFF change starts a new session, so leaving GUIDED releases the target
    new = pose_gate.check()

    # first result: only log the starting state
    if prev == None:
        log(f"POSE GATE {'ON' if new.enabled else 'OFF'} at start: {new.reason}")
        return new, False

    # no change
    if new.enabled == prev.enabled:
        return new, False

    # changed: selector back to SEARCHING, target and pose holds cleared, no-person timer cleared
    pipeline.reset_session()
    no_person.reset()
    log(f"POSE GATE {'ON' if new.enabled else 'OFF'}: {new.reason} -> session reset "
        "(selector SEARCHING, target cleared, pose holds cleared)")
    return new, True


def main():
    """Set up camera + pipeline, then loop over camera frames until Ctrl+C / SIGTERM.
    Each loop iteration: (1) read frame + IMX500 output, (2) if the output is new, run the full pipeline and
    write the follow command, else only stall check + command timeout, (3) send to the viewer, (4) STATUS log."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(PROJECT / "model/pack/network.rpk"))
    ap.add_argument("--out", default=str(PROJECT / "track_run"))
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--shadow-log-max-mb", type=float, default=50.0)
    ap.add_argument("--no-person-land", choices=("on", "off"), default="on",
                    help="on (default, CDR demo): SEARCHING + 0 people for 10 s -> LAND_REQUESTED. off (real flights, "
                         "2026-11-18): the timer never fires; the target's DOUBLE_BICEPS still requests LAND")
    ap.add_argument("--pose-gate", choices=PoseGate.MODES, default="bridge",
                    help="bridge (default, drone): body poses only while the GUIDED bridge is ACTIVE (<out>/"
                         "bridge_state.json); always: poses always on (bench / demo without a bridge)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pose_gate = PoseGate(out, args.pose_gate)
    events = open(out / "updates.jsonl", "a", buffering=1)

    def log(msg):
        print(f"[PI {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def _sigterm(_s, _f):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _sigterm)
    reset_requested = threading.Event()
    reset_source = {"by": "SIGUSR1"}

    def request_reset(by):
        reset_source["by"] = by
        reset_requested.set()
    signal.signal(signal.SIGUSR1, lambda _s, _f: request_reset("SIGUSR1"))  # DEV ONLY, like the Windows "r" key

    t0 = time.monotonic()
    imx500 = IMX500(args.model)
    picam2 = Picamera2(imx500.camera_num)
    config = picam2.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"}, buffer_count=6)
    picam2.configure(config)
    # target_lost_time: a selected person missing from new results for 2.0 s is dropped -> back to SEARCHING
    # (the person must raise one arm again to be re-selected)
    pipeline =ImxTrackingPipeline(new_track_thresh=IMX500_NEW_TRACK_THRESH, target_lost_time=2.0)  # rest = Windows default
    pipeline.selector = PiTargetSelector()  # original TargetSelector + the Pi-only SEARCHING -> LAND_REQUESTED transition
    no_person = NoPersonLandingTimer()  # SEARCHING + 0 people for 10 s (fresh results only) -> LAND_REQUESTED
    no_person_on = args.no_person_land == "on"
    log(f"no-person landing timer {'ON (10 s)' if no_person_on else 'OFF (--no-person-land off)'}; "
        "DOUBLE_BICEPS LAND always on")
    if args.pose_gate == "bridge":
        log(f"pose gate: body poses only while the GUIDED bridge is ACTIVE ({pose_gate.path})")
    else:
        log("pose gate: OFF - body poses always on (--pose-gate always, bench / demo without a bridge)")
    gate = None  # last PoseGate status (None before the first new result)
    frame_size = tuple(config["main"]["size"])
    shadow = create_pi_shadow(str(out / "follow_shadow.jsonl"), args.shadow_log_max_mb, frame_size, metadata={
        "app": "imx_pose_tracking.py (Raspberry Pi)", "model": args.model,
        "new_track_thresh": pipeline.primary.new_track_thresh, "track_buffer": pipeline.primary.track_buffer,
        "time_base": "Pi sensor clock (SensorTimestamp); now = processing time on the same clock"})
    follow_params = display_params()

    def follow_step(now_proc, new):
        return follow_output(pipeline, shadow, now_proc, new)

    log(f"FOLLOW SHADOW MODE: PiFollowController -> {out / 'follow_shadow.jsonl'} | NOTHING SENT | target box "
        f"{follow_params['target']:.0%}, forward below {follow_params['start_below']:.0%}, none above "
        f"{follow_params['upper']:.0%}, max {follow_params['max_fwd']:.2f} m/s, "
        f"{PI_FOLLOW_PARAMS.max_forward_accel:.2f} m/s^2, yaw {follow_params['max_yaw']:.0f} deg/s")
    log(f"model {args.model} | main {config['main']['size']} | ImxTrackingPipeline (Windows, unchanged): BoT-SORT "
        f"new_track_thresh={pipeline.primary.new_track_thresh} track_buffer={pipeline.primary.track_buffer} | "
        f"TrackValidator {CONFIRMATION_TIME}s/{LOST_GRACE_TIME}s | gestures hold {pipeline.stabilizers.hold_time}s | "
        f"TargetSelector state {pipeline.selector.state.value} | detection score > {CONF} | OBSERVATIONAL ONLY | "
        f"pid {os.getpid()} (dev reset: kill -USR1 {os.getpid()})")
    viewer = None if args.no_viewer else ViewerLink(log=log, on_reset=lambda: request_reset("viewer r key"))
    picam2.start()
    log(f"camera started ({time.monotonic() - t0:.1f}s incl. IMX500 network load)")

    last_hash, result_id, result_sensor_ts, clock = None, 0, None, None
    frames, updates, stalls, dropped = 0, 0, 0, 0
    prev_ts, frame_iv = None, collections.deque(maxlen=60)
    win_upd_ms, win_lag_ms, win_results = [], [], 0
    all_upd_ms = collections.deque(maxlen=20000)
    ever_ids, ever_confirmed, prev_present = set(), set(), set()
    prev_candidates: dict = {}
    gesture_events, selection_events = collections.Counter(), collections.Counter()
    cpu0, wall0, t_status = time.process_time(), time.monotonic(), time.monotonic()
    first_result_logged = False
    follow_rec, prev_follow_key = None, None

    def vstate():
        return "on" if viewer and viewer.connected.is_set() else "off"

    try:
        while True:
            # ---- (1) one camera frame + its IMX500 output ----
            req = picam2.capture_request()
            try:
                md = req.get_metadata()
                ts = md.get("SensorTimestamp")
                frames += 1
                if prev_ts is not None and ts:
                    iv = (ts - prev_ts) / 1e6
                    if len(frame_iv) >= 10 and iv > 1.5 * float(np.median(frame_iv)):
                        dropped += int(round(iv / float(np.median(frame_iv)))) - 1
                    frame_iv.append(iv)
                prev_ts = ts
                outputs = imx500.get_outputs(md, add_batch=False)
                is_new = False
                # The IMX500 repeats its last output on frames where no new inference finished. A changed md5 of
                # the output tensors = a NEW result; only new results go through the tracker and controller.
                if outputs is not None:
                    h = hashlib.md5(b"".join(np.ascontiguousarray(o).tobytes() for o in outputs)).hexdigest()
                    if h != last_hash:
                        is_new, last_hash = True, h
                        result_id += 1
                        result_sensor_ts = ts
                        boxes, scores, kpts = parse(outputs)
                        fb, fk = to_frame(boxes, kpts, imx500.get_roi_scaled(req))
                need_frame = is_new or (viewer is not None and viewer.connected.is_set())
                frame = req.make_array("main") if need_frame else None  # BGR (RGB888), copied out of the buffer
                kpi = imx500.get_kpi_info(md)
            finally:
                req.release()

            now = ts / 1e9 if ts else None
            if reset_requested.is_set():
                reset_requested.clear()
                pipeline.reset_session()
                no_person.reset()
                prev_candidates = {}
                log(f"DEV SESSION RESET ({reset_source['by']}): selector -> SEARCHING, target cleared, pose holds cleared "
                    "(tracker / validator keep running) - same as the Windows 'r' key")

            # ---- (2a) NEW result: tracking -> validation -> pose -> selection -> follow command ----
            if is_new:
                if clock is None:
                    clock = pick_clock(ts)
                if not first_result_logged:
                    log(f"first IMX500 result ({time.monotonic() - t0:.1f}s after start)")
                    first_result_logged = True
                t = ts / 1e9
                dets = PoseDetections.from_arrays(fb, scores, np.zeros(len(scores)), fk if len(fk) else None)
                gate, gate_changed = pose_gate_step(pose_gate, gate, pipeline, no_person, log)
                if gate_changed:
                    prev_candidates = {}
                p0 = time.perf_counter()
                result = pipeline.update_new(dets, frame, t, poses_enabled=gate.enabled)  # tracking -> validation -> gestures -> selection
                was_zero = no_person.zero_since is not None
                if not gate.enabled:
                    no_person.reset()  # pose gate OFF: no AI landing decisions at all
                landed = (no_person.observe(t, len(dets), pipeline.selector)  # all detected people, fresh result
                          if no_person_on and gate.enabled else None)
                if landed is not None:
                    result = pipeline.last_result = replace(pipeline.last_result, selection=landed)
                    log(f"NO-PERSON TIMEOUT: 0 people for >= {no_person.timeout_s:.1f}s while SEARCHING -> "
                        f"LAND_REQUESTED (software state only, nothing sent) (viewer {vstate()})")
                elif no_person.zero_since is not None and not was_zero:
                    log(f"no-person timer started (SEARCHING, 0 people, t={t:.3f})")
                elif was_zero and no_person.zero_since is None:
                    log(f"no-person timer cleared ({len(dets)} people / state {pipeline.selector.state.value})")
                follow_rec = follow_step(time.clock_gettime_ns(clock) / 1e9, new=True)
                upd_ms = (time.perf_counter() - p0) * 1000
                lag_ms = (time.clock_gettime_ns(clock) - ts) / 1e6
                updates += 1; win_results += 1
                win_upd_ms.append(upd_ms); win_lag_ms.append(lag_ms); all_upd_ms.append(upd_ms)

                present = {v.tracked_person.track_id: v.state.value for v in result.validated_tracks}
                for tid, st in present.items():
                    if tid not in ever_ids:
                        ever_ids.add(tid); log(f"NEW TRACK id={tid} state={st} (viewer {vstate()})")
                    if st == "CONFIRMED" and tid not in ever_confirmed:
                        ever_confirmed.add(tid); log(f"TRACK CONFIRMED id={tid} (viewer {vstate()})")
                for tid in prev_present - set(present):
                    log(f"track id={tid} not in this result (validator still tracking: "
                        f"{pipeline.primary.validator.is_tracked(tid)})")
                prev_present = set(present)
                for tid, ps in result.pose_states.items():
                    if ps.candidate is not prev_candidates.get(tid) and ps.candidate.value != "NONE":
                        log(f"GESTURE CANDIDATE id={tid} pose={ps.candidate.value} (viewer {vstate()})")
                    if ps.newly_activated:
                        gesture_events[ps.active.value] += 1
                        log(f"GESTURE ACTIVATED id={tid} pose={ps.active.value} command="
                            f"{POSE_TO_COMMAND[ps.active].value} held {ps.held_for:.3f}s (viewer {vstate()})")
                prev_candidates = {tid: ps.candidate for tid, ps in result.pose_states.items()}
                sel = result.selection
                if sel.event is not None:
                    selection_events[sel.event.value] += 1
                    log(f"SELECTION EVENT {sel.event.value} tracks={list(sel.event_track_ids)} -> state "
                        f"{sel.state.value} target={sel.target_id} (observational only) (viewer {vstate()})")
                follow_key = None if follow_rec is None else (follow_rec["state"], follow_rec.get("reason"))
                if follow_key != prev_follow_key:
                    prev_follow_key = follow_key
                    if follow_rec is not None:
                        log(f"FOLLOW (shadow, not sent) {follow_rec['state']} fwd={follow_rec['fwd']:.2f} "
                            f"yaw={follow_rec['yaw']:+.1f} land={follow_rec['land']} [{follow_rec['stage']}] "
                            f"{follow_rec['reason']}")
                events.write(json.dumps({
                    "t": round(t, 4), "rid": result_id, "ndet": len(dets), "upd_ms": round(upd_ms, 2),
                    "lag_ms": round(lag_ms, 1), "viewer": bool(viewer and viewer.connected.is_set()),
                    "pose_gate": gate.enabled,
                    "tracks": [[v.tracked_person.track_id, v.state.value, round(v.tracked_person.confidence, 3)]
                               for v in result.validated_tracks],
                    "poses": {str(tid): [ps.raw_pose.value, ps.candidate.value, round(ps.held_for, 3),
                                         ps.active.value, ps.newly_activated, ps.in_grace]
                              for tid, ps in result.pose_states.items()},
                    "sel": [sel.state.value, sel.target_id, None if sel.event is None else sel.event.value,
                            list(sel.event_track_ids)],
                    "follow": None if follow_rec is None else [follow_rec["state"], follow_rec["fwd"],
                                                               follow_rec["yaw"], follow_rec["land"]]}) + "\n")
            # ---- (2b) no new result on this frame: stall check, and refresh the (timing-out) follow command ----
            elif now is not None:
                stall_sel = pipeline.check_stall(now)
                if clock is not None:
                    follow_rec = follow_step(time.clock_gettime_ns(clock) / 1e9, new=False)
                if stall_sel is not None:
                    no_person.reset()  # an inference stall is not evidence of zero people
                    stalls += 1
                    log(f"STALL: no new IMX500 result for >= {pipeline.no_result_timeout}s -> tracks expired; "
                        f"selection {stall_sel.state.value} event "
                        f"{None if stall_sel.event is None else stall_sel.event.value}")
                    if stall_sel.event is not None:
                        selection_events[stall_sel.event.value] += 1

            # ---- (3) optional PC viewer: frame + everything it draws (display only) ----
            if viewer is not None and viewer.connected.is_set() and frame is not None:
                res = pipeline.last_result
                status = pipeline.target_status(now) if now is not None else None
                fiv = float(np.median(frame_iv)) if frame_iv else None
                meta = {
                    "sensor_ts": ts, "result_id": result_id, "result_sensor_ts": result_sensor_ts, "new": is_new,
                    "cam_fps": None if not fiv else 1000 / fiv, "kpi": kpi,
                    "pi": {"upd_ms": win_upd_ms[-1] if win_upd_ms else None, "processing_on": "raspberry_pi"},
                    "result_age": pipeline.result_age(now) if now is not None else None,
                    "hold_time": pipeline.stabilizers.hold_time,
                    "pose_gate": None if gate is None else {"enabled": gate.enabled, "reason": gate.reason},
                    "no_person": {"elapsed": no_person.elapsed(now), "timeout": no_person.timeout_s},
                    "boxes": [] if res is None else res.detections.xyxy.tolist(),
                    "scores": [] if res is None else res.detections.conf.tolist(),
                    "kpts": [] if res is None else res.detections.keypoints.tolist(),
                    "tracks": [] if res is None else [
                        {"id": v.tracked_person.track_id, "bbox": list(v.tracked_person.bbox),
                         "conf": v.tracked_person.confidence, "state": v.state.value} for v in res.validated_tracks],
                    "t2d": {} if res is None else {str(k): v for k, v in res.track_to_detection.items()},
                    "poses": {} if res is None else {
                        str(tid): {"raw": ps.raw_pose.value, "candidate": ps.candidate.value,
                                   "held_for": ps.held_for, "active": ps.active.value,
                                   "newly_activated": ps.newly_activated, "in_grace": ps.in_grace}
                        for tid, ps in res.pose_states.items()},
                }
                if status is not None:
                    meta.update(selection_meta(res, status))
                meta["follow"] = follow_rec  # Pi FollowController output (shadow, never sent)
                meta["shadow"] = {"enabled": shadow.enabled, "error": shadow.error}
                meta["follow_params"] = follow_params  # reference values for the viewer (62 / 60 / 64 %)
                viewer.send_latest(frame, meta)

            # ---- (4) STATUS log line every STATUS_EVERY_S seconds ----
            wnow = time.monotonic()
            if wnow - t_status >= STATUS_EVERY_S:
                cpu = (time.process_time() - cpu0) / (wnow - wall0) * 100
                res = pipeline.last_result
                cur = {} if res is None else {
                    v.tracked_person.track_id: v.state.value + (f"/{res.pose_states[v.tracked_person.track_id].raw_pose.value}"
                                                               if v.tracked_person.track_id in res.pose_states else "")
                    for v in res.validated_tracks}
                st = pipeline.target_status(now) if now is not None else None
                log(f"STATUS results/s {win_results / (wnow - t_status):4.1f} | updates {updates} | upd_ms p50 "
                    f"{pct(win_upd_ms, 50)} p95 {pct(win_upd_ms, 95)} max {round(max(win_upd_ms), 2) if win_upd_ms else None} "
                    f"| lag_ms p50 {pct(win_lag_ms, 50)} | cam {1000 / float(np.median(frame_iv)) if frame_iv else 0:4.1f} "
                    f"fps, dropped {dropped} | proc CPU {cpu:5.1f}% (one core) RSS {rss_mb():.0f} MB | viewer {vstate()} | "
                    f"tracks {cur} | selection {pipeline.selector.state.value} target={pipeline.selector.target_id} "
                    f"usable={None if st is None else st.usable} ({None if st is None else st.reason}) | "
                    f"no-person {f'{no_person.elapsed(now) or 0:.1f}/{no_person.timeout_s:.0f}s' if no_person_on else 'off'} "
                    f"| follow "
                    f"{'-' if follow_rec is None else follow_rec['state']} (shadow, not sent)")
                win_upd_ms, win_lag_ms, win_results = [], [], 0
                cpu0, wall0, t_status = time.process_time(), wnow, wnow
    except KeyboardInterrupt:
        log("stop requested")
    finally:
        picam2.stop(); picam2.close()
        events.close()
        for line in shadow.close():  # flushes the shadow JSONL writer
            log(line)
        log(f"camera released | frames {frames} updates {updates} stalls {stalls} dropped {dropped} | upd_ms p50 "
            f"{pct(all_upd_ms, 50)} p95 {pct(all_upd_ms, 95)} | ids {sorted(ever_ids)} confirmed {sorted(ever_confirmed)} "
            f"| gesture activations {dict(gesture_events)} | selection events {dict(selection_events)}")


if __name__ == "__main__":
    main()
