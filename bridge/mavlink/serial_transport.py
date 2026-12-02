"""UART transport for the MAVLink adapter. Same interface as transport.Transport: non-blocking bytes.
요약: Pi의 UART(/dev/ttyAMA0)로 FC와 직접 바이트를 주고받는다. 보레이트는 DEFAULT_BAUD 한 곳에서 바꾼다.

    port   default /dev/ttyAMA0 = Pi 5 RP1 UART0 on GPIO14 (TX) / GPIO15 (RX). Not /dev/serial0: on the Pi 5
           that is ttyAMA10, the separate debug-UART connector.
    baud   default 921600 (DEFAULT_BAUD, the single place to change it), 8N1, no flow control.
           Current board: temporary custom PCB, J15 connector = STM32 UART4 = ArduPilot SERIAL1,
           measured at SERIAL1_BAUD = 921600. Earlier Feather STM32F405 bench board: USART6 = SERIAL2 at 115200.
           The flight controller and this value must match; a mismatch shows up as a few garbage bytes per second.

Only bytes are moved: no MAVLink parsing, no heartbeat, no flight logic (all of that stays in MavlinkAdapter and
safety_gate). read() returns at most MAX_READ_BYTES per call without waiting (timeout=0). Serial errors (e.g. the
cable or device disappears) are counted, never raised into the adapter loop, exactly like UdpTransport; the adapter's
heartbeat watchdog handles the loss. A write that times out may leave a partial frame on the wire; the receiver's
MAVLink CRC check discards it.

Concurrent access: the port is opened with exclusive=True (pyserial flock), so a second SerialTransport - in this or
another process - fails to open instead of sharing the UART. Programs that open the port WITHOUT exclusive (e.g. the
feather_uart/ diagnostics) are not blocked by the lock: never run them while this transport is open. Inside one
process a lock serialises read/write/close.
Creating this object opens the serial port: only do it when a real connection is intended.
"""

import threading

import serial

from transport import Transport

DEFAULT_PORT = "/dev/ttyAMA0"
DEFAULT_BAUD = 921600
MAX_READ_BYTES = 4096  # per read() call: ~0.044 s of 921600 baud (~0.36 s of 115200); the rest waits in the kernel buffer
WRITE_TIMEOUT_S = 0.1  # one SET_POSITION_TARGET_LOCAL_NED frame takes ~0.7 ms at 921600 (~5 ms at 115200)


class SerialTransport(Transport):
    def __init__(self, port=DEFAULT_PORT, baud=DEFAULT_BAUD, *, serial_factory=serial.Serial):
        # serial_factory exists for the unit tests (fake serial port); real use keeps serial.Serial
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
            self.ser.reset_input_buffer()  # drop bytes that queued before the adapter existed
        except (serial.SerialException, OSError) as e:
            self.ser.close()
            raise OSError(f"{port}: could not reset input buffer: {e}") from e

    def write(self, data: bytes) -> None:
        with self._lock:
            if self.closed:
                raise OSError("transport closed")
            try:
                n = self.ser.write(bytes(data))
                self.sent_writes += 1
                self.sent_bytes += len(data) if n is None else n
            except (serial.SerialException, OSError) as e:  # SerialTimeoutException is a SerialException
                self.send_errors += 1
                self.last_error = f"write: {e}"

    def read(self) -> bytes:
        with self._lock:
            if self.closed:
                return b""
            try:
                data = self.ser.read(MAX_READ_BYTES)  # timeout=0: returns at once with what is waiting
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
