"""Linux native AIO backend for KV files.

The filename is retained for existing repository imports. This module submits
positioned I/O to Linux AIO and waits before releasing the caller's buffers.
"""

import ctypes
import errno
import os
import platform
from threading import Lock

IOCB_CMD_PREAD = 0
IOCB_CMD_PWRITE = 1

# Linux syscall ABI for the supported 64-bit hosts.
_SYSCALLS = {
    "x86_64": (206, 209, 208, 207),
    "aarch64": (0, 2, 4, 1),
}


class _Iocb(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_uint64),
        ("key", ctypes.c_uint32),
        ("rw_flags", ctypes.c_uint32),
        ("opcode", ctypes.c_uint16),
        ("reqprio", ctypes.c_int16),
        ("fd", ctypes.c_uint32),
        ("buf", ctypes.c_uint64),
        ("nbytes", ctypes.c_uint64),
        ("offset", ctypes.c_int64),
        ("reserved", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("resfd", ctypes.c_uint32),
    ]


class _IoEvent(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_uint64),
        ("obj", ctypes.c_uint64),
        ("result", ctypes.c_int64),
        ("result2", ctypes.c_int64),
    ]


_IocbPtr = ctypes.POINTER(_Iocb)


class LinuxAIO:
    """Submit batches of reads or writes using the kernel's native AIO ABI."""

    def __init__(self, entries=4096):
        if not isinstance(entries, int) or not 1 <= entries <= 0xFFFFFFFF:
            raise ValueError("AIO entries must be a positive uint32")
        supported = _SYSCALLS.get(platform.machine())
        if platform.system() != "Linux" or supported is None or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise OSError(errno.ENOSYS, "Linux AIO requires a supported 64-bit Linux host")
        if ctypes.sizeof(_Iocb) != 64 or ctypes.sizeof(_IoEvent) != 32:
            raise RuntimeError("Unexpected Linux AIO structure sizes")
        self._setup, self._submit, self._getevents, self._destroy = supported
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.syscall.restype = ctypes.c_long
        self._ctx = ctypes.c_ulong()
        self._entries = entries
        self._lock = Lock()
        self.operations = 0
        self.submissions = 0
        self._syscall(self._setup, "io_setup", ctypes.c_uint(entries), ctypes.byref(self._ctx))

    def _syscall(self, number, name, *arguments):
        while True:
            result = self._libc.syscall(ctypes.c_long(number), *arguments)
            if result >= 0:
                return result
            error = ctypes.get_errno()
            if error != errno.EINTR:
                raise OSError(error, f"{name}: {os.strerror(error)}")

    def close(self):
        with self._lock:
            self._close_locked()

    def _close_locked(self):
        if self._ctx.value:
            self._syscall(self._destroy, "io_destroy", self._ctx)
            self._ctx.value = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def transfer(self, ops):
        """Complete (opcode, fd, offset, address, size) operations before returning."""
        pending = []
        for opcode, fd, offset, address, size in ops:
            if opcode not in (IOCB_CMD_PREAD, IOCB_CMD_PWRITE):
                raise ValueError(f"Unsupported AIO opcode {opcode}")
            if size < 0 or offset < 0 or fd < 0 or (size and not address):
                raise ValueError("Invalid AIO descriptor, offset, address or size")
            if size:
                pending.append((opcode, fd, offset, address, size))
        if not pending:
            return

        with self._lock:
            if not self._ctx.value:
                raise OSError(errno.EBADF, "AIO context is closed")
            start = 0
            while start < len(pending):
                batch = pending[start:start + self._entries]
                while batch:
                    consumed, results = self._transfer_batch(batch)
                    retry = []
                    for operation, result in zip(batch, results):
                        opcode, fd, offset, address, size = operation
                        if result < 0:
                            raise OSError(-result, f"AIO opcode {opcode}: {os.strerror(-result)}")
                        if not 0 < result <= size:
                            raise OSError(errno.EIO, f"AIO completed {result} of {size} bytes")
                        if result < size:
                            retry.append((opcode, fd, offset + result, address + result, size - result))
                    batch = retry + batch[consumed:]
                start += self._entries

    def _transfer_batch(self, operations):
        count = len(operations)
        requests = (_Iocb * count)()
        pointers = (_IocbPtr * count)()
        for index, (opcode, fd, offset, address, size) in enumerate(operations):
            request = requests[index]
            request.data = index
            request.opcode = opcode
            request.fd = fd
            request.offset = offset
            request.buf = address
            request.nbytes = size
            pointers[index] = ctypes.pointer(request)

        submitted = self._syscall(self._submit, "io_submit", self._ctx, ctypes.c_long(count), pointers)
        if submitted == 0:
            raise OSError(errno.EAGAIN, "io_submit made no progress")
        self.submissions += 1
        self.operations += submitted
        events = (_IoEvent * submitted)()
        try:
            # With no timeout, wake-ups are retried until all accepted I/Os complete.
            completed = 0
            results = [None] * submitted
            while completed < submitted:
                received = self._syscall(
                    self._getevents, "io_getevents", self._ctx,
                    ctypes.c_long(1), ctypes.c_long(submitted - completed),
                    events, ctypes.c_void_p(),
                )
                for event in events[:received]:
                    results[event.data] = event.result or event.result2
                completed += received
        except BaseException:
            self._close_locked()
            raise
        return submitted, results
