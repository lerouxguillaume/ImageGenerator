"""The engine's loop: one request at a time on the main thread, which is the
one that computes; a thread reads the app's lines (so a cancel is heard while
the card works) and a thread sends the beat.
"""
from __future__ import annotations

import gc
import os
import queue
import sys
import threading
import time
import traceback
from typing import Any

import torch

from . import device as devices
from . import failures, messages, model, run, upscale
from .channel import Channel

BEAT_SECONDS = 1.0


class Cancels:
    """The requests the app asked to stop. A cancel may come before its
    request is taken from the line, so it is kept until that request ends."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ids: set[int] = set()

    def ask(self, id: int) -> None:
        with self._lock:
            self._ids.add(id)

    def asked(self, id: int) -> bool:
        with self._lock:
            return id in self._ids

    def ended(self, id: int) -> None:
        """The ids are the app's count: what is at or under one that ended
        names nothing that can still run."""
        with self._lock:
            self._ids = {i for i in self._ids if i > id}


class Server:
    def __init__(self, channel: Channel, device: torch.device):
        self._channel = channel
        self._device = device
        self._requests: queue.Queue[messages.Request] = queue.Queue()
        self._cancels = Cancels()
        self._model: model.Model | None = None
        self._pending = 0                 # requests read and not answered yet
        self._pending_lock = threading.Lock()

    # ── The reading thread ────────────────────────────────────────────────────

    def start_reading(self) -> None:
        """From here a closed stdin ends the process, whatever it is doing:
        the app is gone, and nothing of the engine must outlive it."""
        threading.Thread(target=self._read, name="requests", daemon=True).start()
        threading.Thread(target=self._beat, name="beat", daemon=True).start()

    def _read(self) -> None:
        for raw in sys.stdin.buffer:
            try:
                request = messages.parse_request(raw.decode("utf-8"))
            except UnicodeDecodeError:
                self._channel.send(messages.failed(None, failures.BAD_INPUT, "a line that is not UTF-8"))
                continue
            except messages.BadMessage as e:
                print(f"Request refused: {e.message}", flush=True)
                self._channel.send(messages.failed(e.id, failures.BAD_INPUT, e.message))
                continue
            if isinstance(request, messages.Cancel):
                print(f"Cancel asked for request {request.id}", flush=True)
                self._cancels.ask(request.id)
                continue
            with self._pending_lock:
                self._pending += 1
            self._requests.put(request)
        print("The app closed the engine's input: the engine ends.", flush=True)
        sys.stderr.flush()
        os._exit(0)

    def _beat(self) -> None:
        """While a request is in hand, whatever the main thread is doing (a
        load, a long decode): the app takes a silence for a hang."""
        while True:
            time.sleep(BEAT_SECONDS)
            with self._pending_lock:
                busy = self._pending > 0
            if busy:
                self._channel.send(messages.beat())

    # ── The main thread ───────────────────────────────────────────────────────

    def serve(self) -> None:
        while True:
            request = self._requests.get()
            try:
                self._channel.send(self._answer(request))
            finally:
                self._cancels.ended(request.id)
                with self._pending_lock:
                    self._pending -= 1

    def _answer(self, request: messages.Request) -> messages.Message:
        id = request.id

        def check_stop() -> None:
            if self._cancels.asked(id):
                raise failures.Stopped()

        try:
            check_stop()
            if isinstance(request, messages.Load):
                self._load(id, request.model_dir, check_stop)
                return messages.done(id)
            if isinstance(request, messages.Release):
                self._release()
                held: dict[str, Any] = dict(devices.memory(self._device))
                return messages.done(id, **held)
            if isinstance(request, messages.Job):
                run.check_job(request)   # before a load that can take a while
                loaded = self._load(id, request.model_dir, check_stop)
                return run.run_job(loaded, request, self._channel.send, check_stop)
            if isinstance(request, messages.Upscale):
                # The loaded model stays: whether the upscaler has room beside
                # it is the app's to settle (it sends a release first, or not).
                return upscale.run_upscale(request, self._device, self._channel.send, check_stop)
            raise failures.BadInput("not a request the engine runs")
        except failures.Stopped:
            print(f"Request {id} stopped", flush=True)
            return messages.done(id, stopped=True)
        except failures.Failure as e:
            print(f"Request {id} failed ({e.kind}): {e.message}", flush=True)
            return messages.failed(id, e.kind, e.message)
        except devices.OutOfMemory as e:
            # What the failed run took stays taken until the model goes: the
            # next request would find no room. It loads the model again on an
            # empty card.
            print(f"Request {id}: out of the card's memory ({e}). The model is released.", flush=True)
            self._release()
            return messages.failed(id, failures.OUT_OF_MEMORY, "The graphics card is out of memory.")
        except Exception as e:
            traceback.print_exc()
            return messages.failed(id, failures.INTERNAL, f"{type(e).__name__}: {e}")

    def _load(self, id: int, model_dir: str, check_stop) -> model.Model:
        """The model of `model_dir`, kept from the request before when it is
        that one. Another one takes its place: never two on the card."""
        if self._model is not None and model.is_loaded(self._model, model_dir):
            return self._model
        # A folder that is not a model is refused with the loaded one kept.
        model.read_info(model_dir)
        self._release()
        self._channel.send(messages.stage(id, messages.STAGE_LOADING))
        try:
            self._model = model.load(model_dir, self._device, check_stop)
        except BaseException:
            self._release()   # the parts a stopped or failed load had put on the card
            raise
        return self._model

    def _release(self) -> None:
        self._model = None
        gc.collect()
        devices.empty_cache(self._device)
