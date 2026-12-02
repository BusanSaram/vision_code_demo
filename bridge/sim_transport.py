"""Simulation-only transport: TCP client to an ArduPilot SITL serial port on THIS machine (not used on the drone).
요약: 시뮬레이터 연결용. 로컬 주소만 허용해서 실제 FC에는 닿을 수 없다.

Only loopback hosts are accepted, so this cannot reach a flight controller. Same interface as the other
transports (non-blocking read/write, close) plus `connected`. fail() closes the socket to simulate a cut link.
"""

import ipaddress
import socket

LOOPBACK_NAMES = {"localhost"}


class LoopbackTcpTransport:
    def __init__(self, host, port, timeout_s=5.0):
        if host not in LOOPBACK_NAMES and not ipaddress.ip_address(host).is_loopback:
            raise PermissionError(f"STEP 17 simulation transport: {host} is not a loopback address")
        self.sock = socket.create_connection((host, port), timeout=timeout_s)
        self.sock.setblocking(False)
        self.connected = True
        self.sent_bytes = self.received_bytes = 0
        self.last_error = None

    def write(self, data):
        if not self.connected:
            return
        try:
            self.sock.sendall(bytes(data))
            self.sent_bytes += len(data)
        except OSError as e:
            self._lost(f"write: {e}")

    def read(self):
        if not self.connected:
            return b""
        try:
            data = self.sock.recv(65536)
        except BlockingIOError:
            return b""
        except OSError as e:
            self._lost(f"read: {e}")
            return b""
        if not data:
            self._lost("read: connection closed by SITL")
            return b""
        self.received_bytes += len(data)
        return data

    def _lost(self, why):
        self.connected, self.last_error = False, why
        try:
            self.sock.close()
        except OSError:
            pass

    def fail(self):
        self._lost("simulated link cut")

    def close(self):
        self._lost("closed")
