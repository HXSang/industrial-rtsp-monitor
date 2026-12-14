"""Mitsubishi SLMP 3E binary — one TCP write of device words. PC client, PLC server."""

from __future__ import annotations

import socket
import struct

DEVICE_CODE = {
    "M": 0x90,
    "L": 0x92,
    "B": 0xA0,
    "D": 0xA8,
    "W": 0xB4,
    "Y": 0x9D,
    "X": 0x9C,
}

CMD_BATCH_WRITE = 0x1401
SUB_WORD = 0x0000


def write_words_frame(
    device: str,
    address: int,
    values: list[int],
    network: int = 0,
    pc: int = 0xFF,
    io_module: int = 0x03FF,
    station: int = 0,
    timer: int = 0x0010,
) -> bytes:
    code = DEVICE_CODE.get(device.upper())
    if code is None:
        raise ValueError(f"SLMP không hỗ trợ device {device}")
    if not values:
        raise ValueError("SLMP write rỗng")
    n = len(values)
    payload = struct.pack("<HH", CMD_BATCH_WRITE, SUB_WORD)
    payload += struct.pack("<I", int(address) & 0xFFFFFF)[:3]
    payload += bytes([code])
    payload += struct.pack("<H", n)
    payload += b"".join(struct.pack("<H", int(v) & 0xFFFF) for v in values)
    body = struct.pack("<H", timer) + payload
    header = bytes([0x50, 0x00, int(network) & 0xFF, int(pc) & 0xFF])
    header += struct.pack("<H", int(io_module) & 0xFFFF)
    header += bytes([int(station) & 0xFF])
    header += struct.pack("<H", len(body))
    return header + body


def parse_response(data: bytes) -> int:
    """Return end code (0 = OK)."""
    if len(data) < 11:
        raise OSError("SLMP response ngắn")
    if data[0] != 0xD0 or data[1] != 0x00:
        raise OSError("SLMP subheader không phải 3E")
    length = struct.unpack_from("<H", data, 7)[0]
    if len(data) < 9 + length:
        raise OSError("SLMP response cắt")
    end_code = struct.unpack_from("<H", data, 9)[0]
    return end_code


class SlmpClient:
    def __init__(self, host: str, port: int = 5000, timeout_s: float = 1.0):
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._sock = None

    def close(self):
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _connect(self):
        if self._sock is not None:
            return
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        sock.settimeout(self.timeout_s)
        self._sock = sock

    def write_words(self, device: str, address: int, values: list[int], **frame_kw):
        req = write_words_frame(device, address, values, **frame_kw)
        try:
            self._connect()
            self._sock.sendall(req)
            buf = self._recv_frame()
        except OSError:
            self.close()
            raise
        end = parse_response(buf)
        if end != 0:
            raise OSError(f"SLMP end code 0x{end:04X}")

    def _recv_frame(self) -> bytes:
        head = self._recv_exact(9)
        length = struct.unpack_from("<H", head, 7)[0]
        rest = self._recv_exact(length)
        return head + rest

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        got = 0
        while got < n:
            piece = self._sock.recv(n - got)
            if not piece:
                raise OSError("SLMP TCP đóng")
            chunks.append(piece)
            got += len(piece)
        return b"".join(chunks)
