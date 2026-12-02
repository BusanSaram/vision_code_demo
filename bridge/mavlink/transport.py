"""Byte transport interface for the MAVLink adapter, plus an in-memory MockTransport for tests.
요약: 모든 연결 방식(UDP, UART, 테스트용)이 같은 write/read/close 세 함수를 갖도록 정한 기본 틀.

The adapter packs and parses MAVLink itself, so a transport only moves bytes. Implementations:
udp_transport.UdpTransport (mavlink-router on the drone), serial_transport.SerialTransport /
uart_reconnect.ReconnectingSerial (direct UART), bridge/sim_transport.py (SITL).
Nothing in this file opens a socket or a serial port.
"""


class Transport:
    """Interface: non-blocking byte pipe."""

    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def read(self) -> bytes:
        """Bytes received since the last call (b"" if none). Must not block."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class MockTransport(Transport):
    """In-memory transport for tests: records every write, returns bytes queued with feed()."""

    def __init__(self):
        self.written: list[bytes] = []
        self._inbox = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        if self.closed:
            raise OSError("transport closed")
        self.written.append(bytes(data))

    def read(self) -> bytes:
        data, self._inbox = bytes(self._inbox), bytearray()
        return data

    def feed(self, data: bytes) -> None:
        """Bytes 'received' from the vehicle side."""
        self._inbox += data

    def close(self) -> None:
        self.closed = True
