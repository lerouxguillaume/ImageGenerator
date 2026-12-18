"""The engine run as the app runs it: `python -m engine` with a pipe for its
messages, its input written line by line."""
import json
import os
import queue
import subprocess
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Engine:
    def __init__(self, *args: str, device: str = "cpu"):
        read_fd, write_fd = os.pipe()
        self.process = subprocess.Popen(
            [sys.executable, "-m", "engine", "--device", device, "--channel-fd", str(write_fd), *args],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            pass_fds=(write_fd,))
        os.close(write_fd)
        self._messages: queue.Queue = queue.Queue()
        self.log: list[str] = []
        self.stdout: list[str] = []
        self._threads = [threading.Thread(target=self._read_channel, args=(read_fd,), daemon=True),
                         threading.Thread(target=self._drain, args=(self.process.stderr, self.log), daemon=True),
                         threading.Thread(target=self._drain, args=(self.process.stdout, self.stdout), daemon=True)]
        for thread in self._threads:
            thread.start()

    def _read_channel(self, fd: int) -> None:
        with os.fdopen(fd, "rb") as channel:
            for line in channel:
                self._messages.put(json.loads(line))
        self._messages.put(None)   # the engine closed its end

    @staticmethod
    def _drain(stream, into: list[str]) -> None:
        for line in stream:
            into.append(line.decode("utf-8", errors="replace").rstrip("\n"))

    def send(self, message) -> None:
        line = message if isinstance(message, str) else json.dumps(message)
        self.process.stdin.write(line.encode("utf-8") + b"\n")
        self.process.stdin.flush()

    def next(self, timeout: float = 60.0):
        """The next message; None once the engine has closed the channel."""
        return self._messages.get(timeout=timeout)

    def until(self, kinds, timeout: float = 60.0) -> list[dict]:
        """The messages up to the first of one of `kinds`, that one included."""
        kinds = (kinds,) if isinstance(kinds, str) else kinds
        seen = []
        while True:
            message = self.next(timeout)
            assert message is not None, f"the engine ended; log:\n{self.log_text()}"
            seen.append(message)
            if message["type"] in kinds:
                return seen

    def request(self, message: dict, timeout: float = 60.0) -> list[dict]:
        """Sends a request and gives every message up to its answer, without the beats."""
        self.send(message)
        return [m for m in self.until(("done", "failed"), timeout) if m["type"] != "beat"]

    def log_text(self) -> str:
        return "\n".join(self.log)

    def close(self) -> int:
        """Closes the engine's input, as the app's end does, and waits for it."""
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            code = self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            raise
        for thread in self._threads:
            thread.join(timeout=5)
        return code


def kinds(messages: list[dict]) -> list[str]:
    return [m["type"] for m in messages]
