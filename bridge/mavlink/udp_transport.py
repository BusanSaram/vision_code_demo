"""UDP transport for the MAVLink adapter. Same interface as transport.Transport: non-blocking bytes.
요약: UDP로 MAVLink 바이트를 주고받는다. 드론에서는 mavlink-router(127.0.0.1:14551)와 연결된다.

On the drone guided_bridge_uart.py --via-router creates it with remote = the router's 127.0.0.1:14551.
The defaults below are from the earlier Windows SITL relay setup.

    local   address the Pi binds (default 0.0.0.0:14550, where the Windows relay sends SITL telemetry)
    remote  the only peer: datagrams are sent to it, and only datagrams FROM it are returned by read()
            (default 192.168.137.1:14551 = mav_relay_win.py on the Ethernet/ICS link)
Datagrams from any other address are dropped and counted. Network errors (e.g. ICMP port unreachable while the
relay is down) are counted, never raised into the adapter loop; the adapter's heartbeat watchdog handles the loss.
Creating this object opens a socket: only do it when a real connection is intended.
"""

import socket

from transport import Transport

DEFAULT_LOCAL = ("0.0.0.0", 14550)
DEFAULT_REMOTE = ("192.168.137.1", 14551)
MAX_DATAGRAMS_PER_READ = 256


class UdpTransport(Transport):
    """Talks to exactly one remote peer; datagrams from anyone else are dropped."""

    def __init__(self, local=DEFAULT_LOCAL, remote=DEFAULT_REMOTE):
        self.remote = (socket.gethostbyname(remote[0]), int(remote[1]))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((local[0], int(local[1])))
        self.sock.setblocking(False)
        self.closed = False
        self.sent_datagrams = 0
        self.received_datagrams = 0
        self.foreign_datagrams = 0
        self.send_errors = 0
        self.recv_errors = 0

    @property
    def local_address(self):
        return self.sock.getsockname()

    def write(self, data: bytes) -> None:
        if self.closed:
            raise OSError("transport closed")
        try:
            self.sock.sendto(bytes(data), self.remote)
            self.sent_datagrams += 1
        except (BlockingIOError, OSError):
            self.send_errors += 1

    def read(self) -> bytes:
        if self.closed:
            return b""
        out = bytearray()
        for _ in range(MAX_DATAGRAMS_PER_READ):
            try:
                data, src = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            except OSError:  # e.g. ECONNREFUSED from an earlier ICMP port unreachable
                self.recv_errors += 1
                continue
            if (src[0], src[1]) != self.remote:
                self.foreign_datagrams += 1
                continue
            self.received_datagrams += 1
            out += data
        return bytes(out)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.sock.close()
