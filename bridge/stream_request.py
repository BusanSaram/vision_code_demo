# Asks the FC to stream the telemetry the bridge needs (SET_MESSAGE_INTERVAL).

from pymavlink.dialects.v20 import ardupilotmega as mav

from flight_tx_lock import FC_COMPID, FC_SYSID, PI_COMPID, PI_SYSID, STREAM_REQUESTS

LINK_LOST_S = 3.0
RETRY_DELAYS_S = (0.0, 3.0, 6.0)
MAX_ATTEMPTS = len(RETRY_DELAYS_S)


class StreamRequester:
    def __init__(self, msg_id, write, on_event=None, start_delay_s=0.0):
        self.msg_id = msg_id
        self.interval_us = STREAM_REQUESTS[msg_id]
        self.name = mav.mavlink_map[msg_id].msgname
        self.stream_timeout_s = max(3.5 * self.interval_us / 1e6, 1.5)
        self._write = write
        self.on_event = on_event or (lambda now, text: None)
        self._start_delay_s = start_delay_s
        self._packer = mav.MAVLink(None, srcSystem=PI_SYSID, srcComponent=PI_COMPID)
        self.state = "WAIT_LINK"
        self.epoch = 0
        self.attempts = 0
        self.requests_total = 0
        self.times = []
        self.last_hb_t = None
        self._sent_t = None
        self._next_try_t = None

    def request_frame(self):
        msg = mav.MAVLink_command_long_message(FC_SYSID, FC_COMPID, mav.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                               self.msg_id, self.interval_us, 0, 0, 0, 0, 0)
        data = msg.pack(self._packer)
        self._packer.seq = (self._packer.seq + 1) % 256
        return data

    def on_message(self, m, now):
        if (m.get_srcSystem(), m.get_srcComponent()) != (FC_SYSID, FC_COMPID):
            return
        if m.get_type() == "HEARTBEAT" and m.autopilot == mav.MAV_AUTOPILOT_ARDUPILOTMEGA:
            if self.last_hb_t is None or now - self.last_hb_t > LINK_LOST_S:
                self.epoch += 1
                self.attempts, self.state, self._sent_t = 0, "WAIT_LINK", None
                self._next_try_t = now + self._start_delay_s
                self.on_event(now, f"{self.name} stream: FC link epoch {self.epoch}")
            self.last_hb_t = now
        elif m.get_msgId() == self.msg_id:
            self.times.append(now)
            del self.times[:-200]
            if self.state == "REQUESTED":
                self.state = "STREAMING"
                self.on_event(now, f"{self.name} stream: arriving (epoch {self.epoch}, attempt {self.attempts})")

    def rate_hz(self, now, window_s=10.0):
        return sum(1 for t in self.times if now - window_s < t <= now) / window_s

    def fresh(self, now):
        return bool(self.times) and now - self.times[-1] <= self.stream_timeout_s

    def update(self, now):
        if self.last_hb_t is None or now - self.last_hb_t > LINK_LOST_S:
            return
        if self.state == "STREAMING":
            if self.fresh(now):
                return
            self.state = "WAIT_LINK" if self.attempts < MAX_ATTEMPTS else "FAILED"
            self._next_try_t = now
            self.on_event(now, f"{self.name} stream: stopped -> {self.state}")
        if self.state == "REQUESTED":
            if now - self._sent_t < self.stream_timeout_s:
                return
            if self.attempts >= MAX_ATTEMPTS:
                self.state = "FAILED"
                self.on_event(now, f"{self.name} stream: FAILED after {self.attempts} requests")
                return
            self.state = "WAIT_LINK"
            self._next_try_t = now + RETRY_DELAYS_S[self.attempts]
        if self.state == "WAIT_LINK" and self.attempts < MAX_ATTEMPTS and now >= (self._next_try_t or now):
            self._write(self.request_frame())
            self.attempts += 1
            self.requests_total += 1
            self._sent_t = now
            self.state = "REQUESTED"
            self.on_event(now, f"{self.name} stream: SET_MESSAGE_INTERVAL({self.msg_id}, {self.interval_us} us) "
                               f"attempt {self.attempts}/{MAX_ATTEMPTS}")
