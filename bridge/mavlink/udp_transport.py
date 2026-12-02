# UDP transport, used when the bridge talks to the FC through mavlink-router.

import socket

from transport import Transport

DEFAULT_LOCAL = ("0.0.0.0", 14550)
DEFAULT_REMOTE = ("192.168.137.1", 14551)
MAX_DATAGRAMS_PER_READ = 256


class UdpTransport(Transport):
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
            except OSError:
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
