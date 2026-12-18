"""Why a request ends without what it asked for. The kinds are the protocol's
(protocol.md, "Failures"): the app maps each to its own message."""
from __future__ import annotations

OUT_OF_MEMORY = "out_of_memory"   # the card's memory
MODEL_LOAD = "model_load"         # a model that cannot be loaded
BAD_INPUT = "bad_input"           # a request the engine cannot take
INTERNAL = "internal"             # anything else: its traceback is in the log

KINDS = (OUT_OF_MEMORY, MODEL_LOAD, BAD_INPUT, INTERNAL)


class Failure(Exception):
    """A request that fails with a kind and a sentence for the user."""
    kind = INTERNAL

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class BadInput(Failure):
    kind = BAD_INPUT


class ModelLoad(Failure):
    kind = MODEL_LOAD


class Stopped(Exception):
    """The request was cancelled. Raised between two steps, two parts of a
    load: never a failure."""


class NonFinite(Exception):
    """A part gave values that are not numbers for one image. The image is
    skipped and the job goes on: the model holds nothing of a run."""

    def __init__(self, part: str, message: str):
        super().__init__(message)
        self.part = part          # "unet" | "vae"
        self.message = message
