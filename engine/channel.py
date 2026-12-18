"""The engine's side of the channel (protocol.md, "The channel"): messages go
out on a pipe of their own, one JSON line each, from any thread. No torch.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import BinaryIO

from . import messages


def open_out(fd: int | None, handle: int | None) -> BinaryIO:
    """The pipe the app gave: a descriptor (POSIX) or a handle (Windows)."""
    if handle is not None:
        if sys.platform != "win32":
            raise OSError("--channel-handle is for Windows")
        import msvcrt
        fd = msvcrt.open_osfhandle(handle, 0)
    if fd is None:
        raise OSError("no channel given")
    os.fstat(fd)   # OSError now for a descriptor that is not open, not at the first message
    return os.fdopen(fd, "wb", buffering=0)


class Channel:
    def __init__(self, out: BinaryIO):
        self._out = out
        self._lock = threading.Lock()

    def send(self, message: messages.Message) -> None:
        """Writes the message whole. The app gone (its end of the pipe closed):
        there is nobody to work for, and the engine ends."""
        line = (messages.encode(message) + "\n").encode("ascii")
        try:
            with self._lock:
                self._out.write(line)
        except (BrokenPipeError, ValueError):
            os._exit(0)
