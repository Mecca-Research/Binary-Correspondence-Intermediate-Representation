"""IF-25: io_uring for batched submission, through the kernel's own interface (no liburing).

`Ring` sets a ring up with `io_uring_setup(2)`, maps its submission and completion queues and
its submission entries, and submits a batch of sends and receives with one `io_uring_enter(2)`.
The batch is the IPC program's rung-I3 comparator: N operations for one system call where the
POSIX path makes N. Ordering needs no barrier from Python: every store this side makes to a
ring is published by the `io_uring_enter` system call that follows it, and every load it makes
from the completion queue follows the system call that waited for it.

Where the kernel refuses a ring (an older kernel, `kernel.io_uring_disabled`, a seccomp policy),
`Ring` raises `Unavailable` with the kernel's reason, and on a host that is not Linux it raises
`Unavailable` before it looks for a C library; a caller that requires io_uring says so.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
import sys

SYS_SETUP, SYS_ENTER = 425, 426  # the same number on every Linux architecture since 5.1
OP_NOP, OP_SEND, OP_RECV = 0, 26, 27
ENTER_GETEVENTS = 1
FEAT_SINGLE_MMAP = 1
OFF_SQ_RING, OFF_CQ_RING, OFF_SQES = 0, 0x8000000, 0x10000000
SQE_SIZE, CQE_SIZE = 64, 16
HOST = sys.platform  # read once; io_uring is looked for only where it is "linux"


class Unavailable(RuntimeError):
    pass


class _Params(ctypes.Structure):
    _fields_ = [
        ("sq_entries", ctypes.c_uint32),
        ("cq_entries", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("sq_thread_cpu", ctypes.c_uint32),
        ("sq_thread_idle", ctypes.c_uint32),
        ("features", ctypes.c_uint32),
        ("wq_fd", ctypes.c_uint32),
        ("resv", ctypes.c_uint32 * 3),
        ("sq_off", ctypes.c_uint32 * 8),  # head tail mask entries flags dropped array resv1
        ("sq_user_addr", ctypes.c_uint64),
        ("cq_off", ctypes.c_uint32 * 8),  # head tail mask entries overflow cqes flags resv1
        ("cq_user_addr", ctypes.c_uint64),
    ]


class Ring:
    def __init__(self, entries: int = 64) -> None:
        if entries < 1 or entries > 4096 or entries & (entries - 1):
            raise ValueError("a ring's entries are a power of two from 1 to 4096")
        if not HOST.startswith("linux"):
            raise Unavailable(f"io_uring is a Linux interface; this host is {HOST}")
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.syscall.restype = ctypes.c_long
        params = _Params()
        fd = self.libc.syscall(
            ctypes.c_long(SYS_SETUP), ctypes.c_uint(entries), ctypes.byref(params)
        )
        if fd < 0:
            raise Unavailable(f"io_uring_setup: {os.strerror(ctypes.get_errno())}")
        self.fd, self.params = fd, params
        sq, cq = list(params.sq_off), list(params.cq_off)
        sq_size = sq[6] + params.sq_entries * 4
        cq_size = cq[5] + params.cq_entries * CQE_SIZE
        try:
            if params.features & FEAT_SINGLE_MMAP:
                size = max(sq_size, cq_size)
                self.sq_ring = self.cq_ring = self._map(size, OFF_SQ_RING)
            else:
                self.sq_ring = self._map(sq_size, OFF_SQ_RING)
                self.cq_ring = self._map(cq_size, OFF_CQ_RING)
            self.sqes = self._map(params.sq_entries * SQE_SIZE, OFF_SQES)
        except OSError as exc:
            os.close(fd)
            raise Unavailable(f"mapping the rings: {exc}") from None
        self.sq_head, self.sq_tail, self.sq_mask, self.sq_array = sq[0], sq[1], sq[2], sq[6]
        self.cq_head, self.cq_tail, self.cq_mask, self.cqes = cq[0], cq[1], cq[2], cq[5]
        self.entries = params.sq_entries
        self.buffers: dict[int, object] = {}
        self.enters = 0

    def _map(self, size: int, offset: int) -> mmap.mmap:
        return mmap.mmap(
            self.fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=offset
        )

    @staticmethod
    def _u32(m: mmap.mmap, at: int) -> int:
        return struct.unpack_from("<I" if struct.pack("=I", 1)[0] == 1 else ">I", m, at)[0]

    @staticmethod
    def _put32(m: mmap.mmap, at: int, value: int) -> None:
        struct.pack_into("=I", m, at, value & 0xFFFFFFFF)

    def _prepare(
        self, index: int, opcode: int, fd: int, buffer, length: int, user_data: int
    ) -> None:
        addr = ctypes.addressof(buffer) if buffer is not None else 0
        struct.pack_into(
            "=BBHiQQIIQHHiQQ", self.sqes, index * SQE_SIZE,
            opcode, 0, 0, fd, 0, addr, length, 0, user_data, 0, 0, 0, 0, 0,
        )  # fmt: skip

    def submit(self, operations) -> list[tuple[int, int]]:
        """Each of (opcode, fd, octets-or-size) as one batch; one io_uring_enter submits them
        all and waits for every completion. Returns (index, result) for each, in completion
        order, and keeps what each receive read in `received[index]`."""
        if len(operations) > self.entries:
            raise ValueError(f"a batch of {len(operations)} past the ring's {self.entries} entries")
        self.received: dict[int, bytes] = {}
        tail = self._u32(self.sq_ring, self.sq_tail)
        mask = self._u32(self.sq_ring, self.sq_mask)
        buffers = []
        for i, (opcode, fd, data) in enumerate(operations):
            if opcode == OP_SEND:
                buf = ctypes.create_string_buffer(bytes(data), len(data))
                length = len(data)
            elif opcode == OP_RECV:
                buf = ctypes.create_string_buffer(int(data))
                length = int(data)
            else:
                buf, length = None, 0
            buffers.append(buf)
            slot = (tail + i) & mask
            self._prepare(slot, opcode, fd, buf, length, i)
            self._put32(self.sq_ring, self.sq_array + slot * 4, slot)
        self._put32(self.sq_ring, self.sq_tail, tail + len(operations))
        done = self.libc.syscall(
            ctypes.c_long(SYS_ENTER),
            ctypes.c_int(self.fd),
            ctypes.c_uint(len(operations)),
            ctypes.c_uint(len(operations)),
            ctypes.c_uint(ENTER_GETEVENTS),
            None,
            ctypes.c_size_t(0),
        )
        self.enters += 1
        if done < 0:
            raise OSError(ctypes.get_errno(), f"io_uring_enter: {os.strerror(ctypes.get_errno())}")
        results = []
        while len(results) < len(operations):
            head = self._u32(self.cq_ring, self.cq_head)
            ctail = self._u32(self.cq_ring, self.cq_tail)
            if head == ctail:
                more = self.libc.syscall(
                    ctypes.c_long(SYS_ENTER), ctypes.c_int(self.fd), ctypes.c_uint(0),
                    ctypes.c_uint(1), ctypes.c_uint(ENTER_GETEVENTS), None, ctypes.c_size_t(0),
                )  # fmt: skip
                self.enters += 1
                if more < 0:
                    raise OSError(ctypes.get_errno(), "io_uring_enter (waiting)")
                continue
            cmask = self._u32(self.cq_ring, self.cq_mask)
            user_data, res, _flags = struct.unpack_from(
                "=QiI", self.cq_ring, self.cqes + (head & cmask) * CQE_SIZE
            )
            self._put32(self.cq_ring, self.cq_head, head + 1)
            results.append((user_data, res))
            if operations[user_data][0] == OP_RECV and res >= 0:
                self.received[user_data] = buffers[user_data].raw[:res]
        return results

    def close(self) -> None:
        for m in {
            id(self.sq_ring): self.sq_ring,
            id(self.cq_ring): self.cq_ring,
            id(self.sqes): self.sqes,
        }.values():
            m.close()
        os.close(self.fd)
