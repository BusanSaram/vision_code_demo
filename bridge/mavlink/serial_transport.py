# Writes bytes to the Pi UART (/dev/ttyAMA0, 921600 baud): Pi TX pin -> FC RX pin.

import threading

import serial

from transport import Transport

DEFAULT_PORT = "/dev/ttyAMA0"
DEFAULT_BAUD = 921600
MAX_READ_BYTES = 4096
WRITE_TIMEOUT_S = 0.1


class SerialTransport(Transport):
    def __init__(self, port=DEFAULT_PORT, baud=DEFAULT_BAUD, *, serial_factory=serial.Serial):
        self.port = port
        self.baud = int(baud)
        self.ser = serial_factory(port=port, baudrate=self.baud, bytesize=serial.EIGHTBITS,
                                  parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE, timeout=0,
                                  write_timeout=WRITE_TIMEOUT_S, xonxoff=False, rtscts=False, dsrdtr=False,
                                  exclusive=True)
        self._lock = threading.Lock()
        self.closed = False
        self.sent_writes = 0
        self.sent_bytes = 0
        self.received_bytes = 0
        self.send_errors = 0
        self.recv_errors = 0
        self.last_error = None
        try:
            self.ser.reset_input_buffer()
        except (serial.SerialException, OSError) as e:
            self.ser.close()
            raise OSError(f"{port}: could not reset input buffer: {e}") from e

    # Called through ReconnectingSerial.write() <- TX lock write(), only after the lock allows the message.
    def write(self, data: bytes) -> None:
        with self._lock:
            if self.closed:
                raise OSError("transport closed")
            try:
                # The bytes leave the Pi here (pyserial -> UART TX pin -> FC RX pin).
                n = self.ser.write(bytes(data))
                self.sent_writes += 1
                self.sent_bytes += len(data) if n is None else n
            except (serial.SerialException, OSError) as e:
                self.send_errors += 1
                self.last_error = f"write: {e}"

    def read(self) -> bytes:
        with self._lock:
            if self.closed:
                return b""
            try:
                data = self.ser.read(MAX_READ_BYTES)
            except (serial.SerialException, OSError) as e:
                self.recv_errors += 1
                self.last_error = f"read: {e}"
                return b""
            self.received_bytes += len(data)
            return bytes(data)

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            try:
                self.ser.close()
            except (serial.SerialException, OSError) as e:
                self.last_error = f"close: {e}"
