"""SerialTransport that reopens itself after a serial error (SerialTransport itself is unchanged inside).
요약: UART 오류가 나면 포트를 닫고 RETRY_S마다 다시 연다 (직접 UART 모드에서만 사용).

SerialTransport counts read/write errors and never raises; it also never reopens. This wrapper closes it on the
first new error and tries to open a fresh one every RETRY_S (the port is opened exclusive, as before). While the
port is closed, read() returns b"" and write() drops the frame (counted). A silent link (wire unplugged, FC off)
is not a serial error: it shows up as a heartbeat timeout in the adapter / lock, not here.
"""

import time

from serial_transport import SerialTransport

RETRY_S = 2.0


class ReconnectingSerial:
    def __init__(self, port, baud, factory=SerialTransport, clock=time.monotonic, on_event=None):
        self.port, self.baud = port, baud
        self._factory = factory
        self._clock = clock
        self.on_event = on_event or (lambda now, text: None)
        self._t = None
        self._errs = (0, 0)
        self._next_open_t = 0.0
        self.opens = 0
        self.disconnects = 0
        self.dropped_writes = 0
        self.written_frames = 0
        self.written_bytes = 0
        self.received_bytes = 0
        self.last_error = None
        self.closed = False
        self._open(self._clock())

    def _open(self, now):
        try:
            self._t = self._factory(self.port, self.baud)
        except Exception as e:  # noqa: BLE001 - serial.SerialException, OSError, lock held by another process
            self._t, self.last_error = None, f"open: {e}"
            self._next_open_t = now + RETRY_S
            self.on_event(now, f"UART open failed ({e}); retry in {RETRY_S} s")
            return
        self.opens += 1
        self._errs = (self._t.recv_errors, self._t.send_errors)
        self.on_event(now, f"UART open {self.port} @ {self.baud} (open #{self.opens})")

    def _check_errors(self, now):
        if self._t is None:
            return
        errs = (self._t.recv_errors, self._t.send_errors)
        if errs != self._errs:
            self.last_error = self._t.last_error
            self.disconnects += 1
            self.on_event(now, f"UART error ({self.last_error}): closing, reopen in {RETRY_S} s")
            try:
                self._t.close()
            finally:
                self._t, self._next_open_t = None, now + RETRY_S

    @property
    def connected(self):
        return self._t is not None

    def read(self):
        if self.closed:
            return b""
        now = self._clock()
        if self._t is None:
            if now >= self._next_open_t:
                self._open(now)
            return b""
        data = self._t.read()
        self._check_errors(now)
        self.received_bytes += len(data)
        return data

    def write(self, data):
        if self.closed or self._t is None:
            self.dropped_writes += 1
            return
        self._t.write(data)
        self._check_errors(self._clock())
        if self._t is None:  # this write failed and closed the port
            self.dropped_writes += 1
        else:
            self.written_frames += 1
            self.written_bytes += len(data)

    def close(self):
        self.closed = True
        if self._t is not None:
            self._t.close()
            self._t = None
