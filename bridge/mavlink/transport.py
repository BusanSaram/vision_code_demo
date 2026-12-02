# Common transport interface (read / write / close).

class Transport:
    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def read(self) -> bytes:
        raise NotImplementedError

    def close(self) -> None:
        pass


class MockTransport(Transport):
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
        self._inbox += data

    def close(self) -> None:
        self.closed = True
