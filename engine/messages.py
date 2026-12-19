"""The messages of the protocol (protocol.md), as the engine reads and writes
them. The one place of their names and fields on this side; the app's is
src/engine. No torch here.

A request is read strictly: a field that is missing, of another type, out of
its range, or that this engine does not know is refused. A field the engine
ignored would be a part of the image the user asked for and did not get.
"""
from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass
from typing import Any

from . import PROTOCOL_VERSION

# ── What the app sends ────────────────────────────────────────────────────────

CHUNK_LENGTH = 77            # tokens of a chunk, begin and end included
MAX_CHUNKS = 16              # far above what the app cuts a prompt into (3)
MAX_SIDE = 8192
MAX_STEPS = 1000
MAX_IMAGES = 1000
MAX_LORAS = 64

# The stages of a request, in `stage` messages.
STAGE_LOADING = "loading_model"
STAGE_APPLYING_LORAS = "applying_loras"
STAGE_ENCODING_TEXT = "encoding_text"
STAGE_ENCODING_IMAGE = "encoding_image"
STAGE_DENOISING = "denoising"
STAGE_HIRES_UPSCALING = "hires_upscaling"
STAGE_HIRES_DENOISING = "hires_denoising"
STAGE_DECODING = "decoding_image"


class BadMessage(Exception):
    """A line that is not a request. `id` is the request's when it could be read."""

    def __init__(self, message: str, id: int | None = None):
        super().__init__(message)
        self.message = message
        self.id = id


@dataclass(frozen=True)
class Chunk:
    """77 tokens of a prompt and the weight of each (protocol.md, "The prompt")."""
    ids: tuple[int, ...]
    weights: tuple[float, ...]
    # The same chunk for SDXL's second encoder, whose padding is not the
    # first one's. None for a model with one encoder.
    ids_2: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ImageSpec:
    seed: int      # for the log only: the noise is in the file
    noise: str     # the starting noise, N(0,1): float32, 4 x height/8 x width/8
    output: str    # where the image is written: 8-bit RGB, height x width x 3
    # The noise of the second pass, at its size; None for a job without one.
    hires_noise: str | None = None


@dataclass(frozen=True)
class TilePlan:
    """An upscaler and the way an image is given to it, tile by tile, as the
    app planned it (protocol.md, "upscale")."""
    model: str                 # the upscaler's .safetensors file
    scale: int                 # what the app takes the upscaler to enlarge by
    tile_width: int            # of every tile, in the image's pixels
    tile_height: int
    xs: tuple[int, ...]        # where the tiles start, along each side
    ys: tuple[int, ...]
    # The weight of a tile's pixels at a side that touches a neighbour, from
    # its edge inwards, in the result's pixels; 1 past it.
    ramp: tuple[float, ...]
    on_cpu: bool               # on the processor, whatever the engine's device


HIRES_LATENT = "latent"
HIRES_PIXEL = "pixel"
HIRES_UPSCALER = "upscaler"
HIRES_MODES = (HIRES_LATENT, HIRES_PIXEL, HIRES_UPSCALER)


@dataclass(frozen=True)
class Hires:
    """A second pass at a larger size (protocol.md, "hires"): what the first
    pass made is enlarged, then run again down a part of the noise levels."""
    # HIRES_LATENT: the latent is enlarged; HIRES_PIXEL: the image it decodes
    # to; HIRES_UPSCALER: that image, by an upscaler first.
    mode: str
    width: int           # of the pass and of the image written, in pixels
    height: int
    # The enlargement, in what is enlarged (latent cells, or pixels): resized
    # to resize_width x resize_height, of which the pass keeps its own size
    # from (left, top). With an upscaler, the resize of its result.
    resize_width: int
    resize_height: int
    left: int
    top: int
    steps: int           # the noise levels of the pass
    start_step: int      # where it starts down them
    upscaler: TilePlan | None = None   # HIRES_UPSCALER only: over the first pass's image


@dataclass(frozen=True)
class Lora:
    """A LoRA of a run: its file and how strongly it is applied."""
    path: str
    strength: float


@dataclass(frozen=True)
class Load:
    id: int
    model_dir: str


@dataclass(frozen=True)
class Release:
    id: int


@dataclass(frozen=True)
class Cancel:
    id: int        # the request to stop


@dataclass(frozen=True)
class Job:
    id: int
    model_dir: str
    width: int
    height: int
    steps: int
    sampler: str
    schedule: str
    guidance: float
    negative_guidance: float
    cfg_rescale: float
    crop_top: int
    crop_left: int
    prompt: tuple[Chunk, ...]
    negative: tuple[Chunk, ...]
    loras: tuple[Lora, ...]
    images: tuple[ImageSpec, ...]
    # An Edit: the image the run starts from (8-bit RGB, height x width x 3, at
    # the job's size) and the step it starts at, down the job's noise levels.
    # None and 0: from noise alone.
    source: str | None = None
    start_step: int = 0
    hires: Hires | None = None
    # Each step message carries the image as the run sees it at that step,
    # for the app's picture of the image forming.
    preview: bool = False


@dataclass(frozen=True)
class Upscale:
    """An image enlarged by an upscaler (protocol.md, "upscale"), tile by
    tile as the app cut it."""
    id: int
    input: str                 # the image: 8-bit RGB, height x width x 3
    width: int
    height: int
    output: str                # the result, the same form, the plan's scale times each side
    plan: TilePlan


Request = Load | Release | Cancel | Job | Upscale


class _Fields:
    """The fields of one JSON object, each taken once and checked; done()
    refuses what was not taken."""

    def __init__(self, data: Any, what: str, id: int | None = None):
        if not isinstance(data, dict):
            raise BadMessage(f"{what}: not an object", id)
        self._data = dict(data)
        self.what = what
        self.id = id

    def _take(self, name: str) -> Any:
        if name not in self._data:
            raise BadMessage(f"{self.what}: no \"{name}\"", self.id)
        return self._data.pop(name)

    def _bad(self, name: str, why: str) -> BadMessage:
        return BadMessage(f"{self.what}: \"{name}\" {why}", self.id)

    def integer(self, name: str, low: int, high: int) -> int:
        value = self._take(name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._bad(name, "is not a whole number")
        if not low <= value <= high:
            raise self._bad(name, f"is {value}, outside {low} to {high}")
        return value

    def number(self, name: str, low: float, high: float) -> float:
        value = self._take(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise self._bad(name, "is not a number")
        if not math.isfinite(value) or not low <= value <= high:
            raise self._bad(name, f"is {value}, outside {low} to {high}")
        return float(value)

    def text(self, name: str) -> str:
        value = self._take(name)
        if not isinstance(value, str) or not value:
            raise self._bad(name, "is not a text")
        return value

    def items(self, name: str, low: int, high: int) -> list[Any]:
        value = self._take(name)
        if not isinstance(value, list):
            raise self._bad(name, "is not a list")
        if not low <= len(value) <= high:
            raise self._bad(name, f"has {len(value)} items, outside {low} to {high}")
        return value

    def flag(self, name: str) -> bool:
        value = self._take(name)
        if not isinstance(value, bool):
            raise self._bad(name, "is not true or false")
        return value

    def has(self, name: str) -> bool:
        return name in self._data

    def done(self) -> None:
        if self._data:
            names = ", ".join(sorted(self._data))
            raise BadMessage(f"{self.what}: this engine does not know \"{names}\"", self.id)


_MAX_ID = 2**53   # what a JSON number holds exactly


def _chunks(fields: _Fields, name: str) -> tuple[Chunk, ...]:
    chunks = []
    for item in fields.items(name, 1, MAX_CHUNKS):
        chunk = _Fields(item, f"a chunk of \"{name}\"", fields.id)
        ids = chunk.items("ids", CHUNK_LENGTH, CHUNK_LENGTH)
        weights = chunk.items("weights", CHUNK_LENGTH, CHUNK_LENGTH)
        ids_2 = chunk.items("ids_2", CHUNK_LENGTH, CHUNK_LENGTH) if chunk.has("ids_2") else None
        chunk.done()
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids + (ids_2 or [])):
            raise BadMessage(f"\"{name}\": a token id is not a whole number", fields.id)
        if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) for w in weights):
            raise BadMessage(f"\"{name}\": a weight is not a number", fields.id)
        chunks.append(Chunk(tuple(ids), tuple(float(w) for w in weights),
                            None if ids_2 is None else tuple(ids_2)))
    return tuple(chunks)


def _hires(data: Any, base_width: int, base_height: int, id: int) -> Hires:
    fields = _Fields(data, "the hires pass of the job", id)
    mode = fields.text("mode")
    if mode not in HIRES_MODES:
        raise BadMessage(f"job: this engine does not know the hires mode \"{mode}\"", id)
    width = fields.integer("width", 8, MAX_SIDE)
    height = fields.integer("height", 8, MAX_SIDE)
    if width % 8 or height % 8:
        raise BadMessage(f"job: the hires pass's {width} x {height} is not a size in eighths", id)
    resize_width = fields.integer("resize_width", 1, 2 * MAX_SIDE)
    resize_height = fields.integer("resize_height", 1, 2 * MAX_SIDE)
    left = fields.integer("left", 0, 2 * MAX_SIDE)
    top = fields.integer("top", 0, 2 * MAX_SIDE)
    steps = fields.integer("steps", 1, MAX_STEPS)
    start_step = fields.integer("start_step", 0, MAX_STEPS)
    upscaler = None
    if mode == HIRES_UPSCALER:
        # Over the image of the first pass, whose size is the job's.
        plan = _Fields(fields._take("upscaler"), "the upscaler of the hires pass", id)
        upscaler = _tile_plan(plan, base_width, base_height, id)
        plan.done()
    fields.done()
    if start_step >= steps:
        raise BadMessage(f"job: the hires pass's \"start_step\" is {start_step}, which leaves no step of "
                         f"{steps} to run", id)
    # What the pass keeps of the enlargement is inside it, and an enlargement
    # is never smaller than what it is made from.
    unit = 8 if mode == HIRES_LATENT else 1
    kept_w, kept_h = width // unit, height // unit
    if left + kept_w > resize_width or top + kept_h > resize_height:
        raise BadMessage(f"job: the hires pass keeps {kept_w} x {kept_h} from ({left}, {top}), outside its "
                         f"enlargement of {resize_width} x {resize_height}", id)
    # (An upscaler's result is often larger than the pass: its resize may reduce.)
    if upscaler is None and (resize_width < base_width // unit or resize_height < base_height // unit):
        raise BadMessage(f"job: the hires pass's {resize_width} x {resize_height} is smaller than the first "
                         f"pass's {base_width // unit} x {base_height // unit}", id)
    return Hires(mode=mode, width=width, height=height, resize_width=resize_width, resize_height=resize_height,
                 left=left, top=top, steps=steps, start_step=start_step, upscaler=upscaler)


def _job(fields: _Fields, id: int) -> Job:
    model_dir = fields.text("model_dir")
    width = fields.integer("width", 8, MAX_SIDE)
    height = fields.integer("height", 8, MAX_SIDE)
    if width % 8 or height % 8:
        raise BadMessage(f"job: {width} x {height} is not a size in eighths", id)
    steps = fields.integer("steps", 1, MAX_STEPS)
    sampler = fields.text("sampler")
    schedule = fields.text("schedule")
    guidance = fields.number("guidance", -100.0, 100.0)
    negative_guidance = fields.number("negative_guidance", -100.0, 100.0)
    cfg_rescale = fields.number("cfg_rescale", 0.0, 1.0)
    crop_top = fields.integer("crop_top", 0, MAX_SIDE)
    crop_left = fields.integer("crop_left", 0, MAX_SIDE)
    prompt = _chunks(fields, "prompt")
    negative = _chunks(fields, "negative")
    if len(prompt) != len(negative):
        raise BadMessage("job: the two prompts do not have the same number of chunks", id)
    loras = []
    for item in fields.items("loras", 0, MAX_LORAS):
        lora = _Fields(item, "a LoRA of the job", id)
        loras.append(Lora(path=lora.text("path"), strength=lora.number("strength", -100.0, 100.0)))
        lora.done()
    images = []
    for item in fields.items("images", 1, MAX_IMAGES):
        image = _Fields(item, "an image of the job", id)
        images.append(ImageSpec(seed=image.integer("seed", -(2**63), 2**63 - 1),
                                noise=image.text("noise"), output=image.text("output"),
                                hires_noise=image.text("hires_noise") if image.has("hires_noise") else None))
        image.done()
    hires = _hires(fields._take("hires"), width, height, id) if fields.has("hires") else None
    for spec in images:
        if (spec.hires_noise is None) != (hires is None):
            raise BadMessage("job: an image has no \"hires_noise\" for the job's hires pass" if hires
                             else "job: an image has a \"hires_noise\" and the job no hires pass", id)
    start_step = fields.integer("start_step", 0, MAX_STEPS)
    source = fields.text("source") if fields.has("source") else None
    if start_step >= steps:
        raise BadMessage(f"job: \"start_step\" is {start_step}, which leaves no step of {steps} to run", id)
    if start_step > 0 and source is None:
        raise BadMessage(f"job: \"start_step\" is {start_step} with no \"source\" to start from", id)
    if source is not None and start_step == 0:
        # A run from its first step starts from noise alone: nothing of the
        # image would be read.
        raise BadMessage("job: a \"source\" with \"start_step\" 0, which reads nothing of it", id)
    preview = fields.flag("preview")
    fields.done()
    return Job(id=id, model_dir=model_dir, width=width, height=height, steps=steps, sampler=sampler,
               schedule=schedule, guidance=guidance, negative_guidance=negative_guidance,
               cfg_rescale=cfg_rescale, crop_top=crop_top, crop_left=crop_left, prompt=prompt,
               negative=negative, loras=tuple(loras), images=tuple(images), source=source,
               start_step=start_step, hires=hires, preview=preview)


def _starts(fields: _Fields, name: str, length: int, tile: int, id: int) -> tuple[int, ...]:
    """Where the tiles start along one side: from its first pixel to its
    last, each tile inside the image and none leaving a gap."""
    starts = fields.items(name, 1, MAX_SIDE)
    if any(isinstance(s, bool) or not isinstance(s, int) for s in starts):
        raise BadMessage(f"upscale: a start of \"{name}\" is not a whole number", id)
    reached = 0
    for start in starts:
        if start < 0 or start > reached or start + tile > length:
            raise BadMessage(f"upscale: the tiles of \"{name}\" do not cover the image's {length} pixels", id)
        reached = start + tile
    if starts[0] != 0 or reached != length:
        raise BadMessage(f"upscale: the tiles of \"{name}\" do not cover the image's {length} pixels", id)
    return tuple(starts)


def _tile_plan(fields: _Fields, width: int, height: int, id: int) -> TilePlan:
    """The plan's fields of `fields`, for an image of width x height."""
    model = fields.text("model")
    scale = fields.integer("scale", 1, 16)
    tile_width = fields.integer("tile_width", 1, width)
    tile_height = fields.integer("tile_height", 1, height)
    xs = _starts(fields, "xs", width, tile_width, id)
    ys = _starts(fields, "ys", height, tile_height, id)
    ramp = fields.items("ramp", 0, MAX_SIDE)
    if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not 0.0 < w <= 1.0 for w in ramp):
        raise BadMessage("upscale: a weight of \"ramp\" is not above 0 and at most 1", id)
    # Two ramps of a tile never meet: only a side with several tiles has any.
    for count, tile in ((len(xs), tile_width), (len(ys), tile_height)):
        if count > 1 and len(ramp) > tile * scale // 2:
            raise BadMessage(f"upscale: a \"ramp\" of {len(ramp)} weights is more than half a tile", id)
    on_cpu = fields.flag("on_cpu")
    return TilePlan(model=model, scale=scale, tile_width=tile_width, tile_height=tile_height, xs=xs, ys=ys,
                    ramp=tuple(float(w) for w in ramp), on_cpu=on_cpu)


def _upscale(fields: _Fields, id: int) -> Upscale:
    input = fields.text("input")
    width = fields.integer("width", 1, MAX_SIDE)
    height = fields.integer("height", 1, MAX_SIDE)
    output = fields.text("output")
    plan = _tile_plan(fields, width, height, id)
    fields.done()
    return Upscale(id=id, input=input, width=width, height=height, output=output, plan=plan)


def parse_request(line: str) -> Request:
    """One line of the app. BadMessage when it is not a request of this protocol."""
    try:
        data = json.loads(line)
    except ValueError as e:
        raise BadMessage(f"not JSON ({e})") from None
    fields = _Fields(data, "request")
    id = fields.integer("id", 0, _MAX_ID)
    fields.id = id
    kind = fields.text("type")
    fields.what = kind
    if kind == "job":
        return _job(fields, id)
    if kind == "upscale":
        return _upscale(fields, id)
    request: Request
    if kind == "load":
        request = Load(id, fields.text("model_dir"))
    elif kind == "release":
        request = Release(id)
    elif kind == "cancel":
        request = Cancel(id)
    else:
        raise BadMessage(f"this engine does not know the request \"{kind}\"", id)
    fields.done()
    return request


# ── What the engine sends ─────────────────────────────────────────────────────

Message = dict[str, Any]


def ready(versions: dict[str, str], device: dict[str, Any]) -> Message:
    return {"type": "ready", "protocol": PROTOCOL_VERSION, "versions": versions, "device": device}


# Why an engine cannot start: its packages are not the pinned ones, the device
# asked for is not there, anything else.
FATAL_ENVIRONMENT = "environment"
FATAL_DEVICE = "device"
FATAL_INTERNAL = "internal"


def fatal(kind: str, message: str) -> Message:
    """Sent in place of `ready`; the engine then exits."""
    return {"type": "fatal", "kind": kind, "message": message}


def beat() -> Message:
    return {"type": "beat"}


def stage(id: int, name: str) -> Message:
    return {"type": "stage", "id": id, "stage": name}


def step(id: int, image: int, step: int, steps: int, latent: tuple[str, int, int] | None = None) -> Message:
    """`latent`, for a job that asked for its preview: the step's estimate of
    the image (text, width, height: latent_text below)."""
    message: Message = {"type": "step", "id": id, "image": image, "step": step, "steps": steps}
    if latent is not None:
        message["latent"], message["latent_width"], message["latent_height"] = latent
    return message


def latent_text(planes: bytes, width: int, height: int) -> tuple[str, int, int]:
    """A latent of 4 planes of height x width cells, as a step message carries
    it: its values in half precision, little-endian, plane after plane, row by
    row, in base64."""
    if len(planes) != 4 * width * height * 2:
        raise ValueError(f"a latent of {len(planes)} bytes for {width} x {height} cells")
    return base64.b64encode(planes).decode("ascii"), width, height


def tile(id: int, tile: int, tiles: int) -> Message:
    return {"type": "tile", "id": id, "tile": tile, "tiles": tiles}


def image(id: int, index: int, path: str, width: int, height: int) -> Message:
    return {"type": "image", "id": id, "image": index, "path": path, "width": width, "height": height}


def skipped(id: int, index: int, part: str, message: str) -> Message:
    return {"type": "skipped", "id": id, "image": index, "part": part, "message": message}


def done(id: int, *, stopped: bool = False, **result: Any) -> Message:
    return {"type": "done", "id": id, "stopped": stopped, **result}


def failed(id: int | None, kind: str, message: str) -> Message:
    return {"type": "failed", "id": id, "kind": kind, "message": message}


def encode(message: Message) -> str:
    """One line, ASCII only: a path with an accent crosses any pipe."""
    return json.dumps(message, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
