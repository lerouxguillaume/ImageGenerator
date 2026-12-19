"""The LoRAs of a run, fused into the loaded model's weights, and the model
given back as it was.

The reading of a file and the change of a weight are the app's own rules,
ported from src/sd/core/LoraParser.cpp and LoraMath.cpp, and held to them by
tests/engine/lora_parity.json. diffusers' own loader with PEFT was measured and
not taken (roadmap_engine.md, step 5): it refuses a kind of file these rules
read, and builds an adapter beside each layer where a run only needs the sum.

A fused weight is always the original plus the changes of all the run's
LoRAs, summed in fp32 and narrowed once. Nothing is ever added to a weight
that is already fused, and nothing is taken off one: subtracting in fp16 does
not give the original back (measured: every tensor differs). The original of
each changed weight is kept in the computer's memory and put back, the same
bytes.
"""
from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import torch

from .failures import BadInput
from .messages import Lora
from .model import Model

COMPONENTS = ("unet", "text_encoder", "text_encoder_2")

# A tensor's component, by the kohya prefix of its name. `lora_te2_` before
# `lora_te_`: the longer one first.
_PREFIXES = (("lora_unet_", "unet"), ("lora_te2_", "text_encoder_2"),
             ("lora_te1_", "text_encoder"), ("lora_te_", "text_encoder"))

# The kinds of adapter whose layers are not applied, by the tensor that marks
# one layer of them: another kind of maths. Counted and named in the log.
_NOT_APPLIED = ((".hada_w1_a", "LoHa"), (".lokr_w1", "LoKr"), (".lokr_w1_a", "LoKr"))

_RESNET_LAYERS = {"in_layers_2": "conv1", "emb_layers_1": "time_emb_proj",
                  "out_layers_3": "conv2", "skip_connection": "conv_shortcut"}
_ATTENTION_TAILS = ("transformer_blocks_", "proj_in", "proj_out")


# ── The names ─────────────────────────────────────────────────────────────────

def _index(text: str, pos: int) -> tuple[int, int] | None:
    """"<digits>_" at `pos`: the number and where the rest starts."""
    end = pos
    while end < len(text) and text[end].isascii() and text[end].isdigit() and end - pos < 4:
        end += 1
    if end == pos or end >= len(text) or text[end] != "_":
        return None
    return int(text[pos:end]), end + 1


def ldm_unet_name(body: str) -> str:
    """A UNet layer's name as the original Stable Diffusion code has it
    (`input_blocks_4_1_...`, what an SDXL LoRA is written with) in diffusers'
    words (`down_blocks_1_attentions_0_...`); a name that is already one of
    those, or that is not a layer a LoRA can change, comes back as it is.

    In an input or output block, sub-module 0 is the resnet and 1 the
    attention. SD 1.5 and SDXL both have 2 resnets per down block and 3 per up
    block, so three blocks in a row make one of diffusers'; the third input
    block of a group is the downsampler (sub-module 0, "op"), and the
    upsampler is the last sub-module of the third output block (1 when the
    block has no attention, else 2).
    """
    if body == "input_blocks_0_0":
        return "conv_in"
    if body == "out_2":
        return "conv_out"

    def block(side: str, number: int, kind: str, layer: int, tail: str) -> str:
        return f"{side}_blocks_{number}_{kind}_{layer}_{tail}"

    def attention(tail: str) -> bool:
        return tail.startswith(_ATTENTION_TAILS)

    if body.startswith("input_blocks_"):
        first = _index(body, 13)
        second = _index(body, first[1]) if first else None
        if first is None or second is None:
            return body
        (i, _), (sub, rest) = first, second
        tail = body[rest:]
        if i == 0:
            return body
        number, layer = (i - 1) // 3, (i - 1) % 3
        if sub == 1:
            return body if layer == 2 or not attention(tail) else block("down", number, "attentions", layer, tail)
        if sub != 0:
            return body
        if layer == 2:
            return block("down", number, "downsamplers", 0, "conv") if tail == "op" else body
        name = _RESNET_LAYERS.get(tail)
        return block("down", number, "resnets", layer, name) if name else body
    if body.startswith("output_blocks_"):
        first = _index(body, 14)
        second = _index(body, first[1]) if first else None
        if first is None or second is None:
            return body
        (i, _), (sub, rest) = first, second
        tail = body[rest:]
        if sub == 0:
            name = _RESNET_LAYERS.get(tail)
            return block("up", i // 3, "resnets", i % 3, name) if name else body
        if sub == 1 and attention(tail):
            return block("up", i // 3, "attentions", i % 3, tail)
        if sub in (1, 2) and i % 3 == 2 and tail == "conv":
            return block("up", i // 3, "upsamplers", 0, "conv")
        return body
    if body.startswith("middle_block_"):
        first = _index(body, 13)
        if first is None:
            return body
        sub, rest = first
        tail = body[rest:]
        if sub == 1:
            return "mid_block_attentions_0_" + tail if attention(tail) else body
        if sub not in (0, 2):
            return body
        name = _RESNET_LAYERS.get(tail)
        return f"mid_block_resnets_{sub // 2}_{name}" if name else body
    return body


def component_of(key: str) -> tuple[str, int] | None:
    """The component a tensor of a LoRA file belongs to and the length of its
    prefix; None for any other name."""
    for prefix, component in _PREFIXES:
        if key.startswith(prefix):
            return component, len(prefix)
    return None


# ── The file's layers ─────────────────────────────────────────────────────────

@dataclass
class Layer:
    """One layer of a LoRA. `mid` is the form of a k x k convolution in three
    parts (LyCORIS "tucker"): down [b, in, 1, 1], mid [a, b, k, k],
    up [out, a, 1, 1]. The plain form keeps the kernel in down and has none."""
    down: torch.Tensor | None = None
    mid: torch.Tensor | None = None
    up: torch.Tensor | None = None
    alpha: float = 0.0     # 0: the rank


@dataclass
class Parsed:
    """A file's layers by component, each by its layer's name (the prefix
    gone, the UNet's in diffusers' words), and how many layers of a kind that
    is not applied each component has."""
    layers: dict[str, dict[str, Layer]] = field(default_factory=lambda: {c: {} for c in COMPONENTS})
    not_applied: dict[str, dict[str, int]] = field(default_factory=lambda: {c: {} for c in COMPONENTS})


_PARTS = ((".lora_down.weight", "down"), (".lora_mid.weight", "mid"), (".lora_up.weight", "up"))


def parse(tensors: Mapping[str, torch.Tensor]) -> Parsed:
    """The tensors of a LoRA file grouped into layers. A tensor whose name is
    not a LoRA's is passed over."""
    parsed = Parsed()
    for key, tensor in tensors.items():
        found = component_of(key)
        if found is None:
            continue
        component, prefix = found
        body = key[prefix:]
        if component == "unet":
            # The layer's name only is translated, not what follows its dot.
            name, dot, rest = body.partition(".")
            body = ldm_unet_name(name) + dot + rest
        kind = next((kind for suffix, kind in _NOT_APPLIED if body.endswith(suffix)), None)
        if kind is not None:
            counts = parsed.not_applied[component]
            counts[kind] = counts.get(kind, 0) + 1
            continue
        layers = parsed.layers[component]
        for suffix, part in _PARTS:
            if body.endswith(suffix):
                if tensor.is_floating_point():
                    setattr(layers.setdefault(body[:-len(suffix)], Layer()), part, tensor)
                break
        else:
            if body.endswith(".alpha") and tensor.numel() > 0 and tensor.is_floating_point():
                layers.setdefault(body[:-6], Layer()).alpha = float(tensor.flatten()[0])
    return parsed


# ── The change of one weight ──────────────────────────────────────────────────

def why_not(layer: Layer) -> str | None:
    """Why a layer of a file cannot be a change, or None. The file is not
    trusted: no shape is read before it is known to be there."""
    if layer.down is None or layer.up is None:
        return "missing up or down"
    down, up = layer.down, layer.up
    if down.ndim == 0 or up.ndim == 0 or 0 in down.shape or up.shape[0] == 0:
        return "malformed up/down shape"
    rank = down.shape[0]
    if layer.mid is None:
        return None if up.numel() == up.shape[0] * rank else "up/down rank mismatch"
    mid = layer.mid
    if mid.ndim != 4 or 0 in mid.shape or mid.shape[1] != rank:
        return "malformed mid shape"
    return None if up.numel() == up.shape[0] * mid.shape[0] else "up/mid/down rank mismatch"


def delta_shape(layer: Layer) -> tuple[int, int]:
    """(out, the rest): the rows of the change and how many values each has.
    Of a layer why_not() has nothing against."""
    assert layer.down is not None and layer.up is not None
    rest = layer.down[0].numel()
    if layer.mid is not None:
        rest *= layer.mid.shape[2] * layer.mid.shape[3]
    return layer.up.shape[0], rest


def delta(layer: Layer, strength: float, device: torch.device | str = "cpu") -> torch.Tensor:
    """What the layer adds to its weight at this strength, in fp32, as
    [out, the rest]: strength x alpha / rank x (up x [mid x] down). An alpha
    that is missing, zero or negative is the rank: the change as it is."""
    assert layer.down is not None and layer.up is not None
    down = layer.down.to(device=device, dtype=torch.float32)
    up = layer.up.to(device=device, dtype=torch.float32)
    rank = down.shape[0]
    scale = strength * ((layer.alpha if layer.alpha > 0.0 else float(rank)) / float(rank))
    if layer.mid is None:
        return (up.reshape(up.shape[0], rank) @ down.reshape(rank, -1)) * scale
    mid = layer.mid.to(device=device, dtype=torch.float32)
    change = torch.einsum("oa,abhw,bi->oihw", up.reshape(up.shape[0], mid.shape[0]), mid, down.reshape(rank, -1))
    return change.reshape(up.shape[0], -1) * scale


# ── The model's layers ────────────────────────────────────────────────────────

def weights_by_name(component: str, module: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    """The weights a LoRA can change, by the name a LoRA file gives their
    layer: the layer's path with "_" for its dots. A text encoder's begin with
    `text_model_` in every file, whether or not this transformers nests it."""
    found: dict[str, torch.nn.Parameter] = {}
    doubles: set[str] = set()
    for name, parameter in module.named_parameters():
        if not name.endswith(".weight") or parameter.ndim not in (2, 4):
            continue
        path = name[:-len(".weight")]
        if component != "unet" and not path.startswith("text_model."):
            path = "text_model." + path
        key = path.replace(".", "_")
        if key in found:
            doubles.add(key)
        found[key] = parameter
    # Two layers one name could mean: neither is changed.
    for key in doubles:
        del found[key]
    return found


# ── Fusing ────────────────────────────────────────────────────────────────────

def _name(lora: Lora) -> str:
    return os.path.basename(lora.path)


def identity(lora: Lora) -> tuple[str, float, int, int]:
    """What says a fused LoRA is still the one asked for: its file as it is
    now, and its strength. A training that writes the file again is another
    LoRA under the same name."""
    try:
        info = os.stat(lora.path)
    except OSError:
        raise BadInput(f"Could not read the LoRA file: {lora.path}") from None
    return (os.path.abspath(lora.path), lora.strength, info.st_size, info.st_mtime_ns)


def _read(lora: Lora) -> Parsed:
    from safetensors.torch import load_file
    try:
        return parse(load_file(lora.path))
    except MemoryError:
        raise
    except Exception as e:   # whatever a file that is not a LoRA's gives
        raise BadInput(f"The LoRA file {_name(lora)} could not be read. ({type(e).__name__}: {e})") from None


def restore(model: Model) -> bool:
    """The model as it was loaded: every changed weight gets its original
    back, the same bytes. Whether a text encoder was among them."""
    text = any(component != "unet" for component, _ in model.originals)
    with torch.no_grad():
        for (component, name), original in model.originals.items():
            weight = _parts(model)[component][name]
            weight.copy_(original.to(weight.device))
    model.originals.clear()
    model.fused = ()
    if text:
        model.texts.clear()
    return text


def _parts(model: Model) -> dict[str, dict[str, torch.nn.Parameter]]:
    """The model's weights by component and name, made once."""
    if not model.lora_targets:
        modules = {"unet": model.unet, "text_encoder": model.text_encoder, "text_encoder_2": model.text_encoder_2}
        model.lora_targets.update({c: weights_by_name(c, m) for c, m in modules.items() if m is not None})
    return model.lora_targets


def apply(model: Model, loras: tuple[Lora, ...], check_stop: Callable[[], None],
          starting: Callable[[], None] = lambda: None) -> bool:
    """Makes the model the one of these LoRAs at these strengths, and of
    nothing else. False when it already is: nothing is touched. `starting` is
    called once before any weight changes.

    Stopped, or failed, in the middle: the model is given back as it was
    loaded, never half fused. A fused weight that is not numbers refuses the
    run and names the LoRAs that change it: an image made with a part of a
    LoRA would be saved as one made with it.
    """
    wanted = tuple(identity(lora) for lora in loras)
    if wanted == model.fused:
        return False
    starting()
    t0 = time.perf_counter()
    try:
        restore(model)
        if loras:
            _fuse(model, loras, check_stop)
    except BaseException:
        restore(model)
        raise
    model.fused = wanted
    kept = sum(o.numel() * o.element_size() for o in model.originals.values())
    print(f"LoRAs fused in {(time.perf_counter() - t0) * 1000:.0f} ms: {len(loras)} file(s), "
          f"{len(model.originals)} weight(s) changed, their originals kept in {kept / 2**20:.0f} MiB of memory"
          if loras else f"Model given back without a LoRA in {(time.perf_counter() - t0) * 1000:.0f} ms", flush=True)
    return True


@torch.no_grad()
def _fuse(model: Model, loras: tuple[Lora, ...], check_stop: Callable[[], None]) -> None:
    parts = _parts(model)
    # Which layer of which LoRA changes which weight, in the order first met.
    steps: dict[tuple[str, str], list[tuple[int, Layer]]] = {}
    for index, lora in enumerate(loras):
        check_stop()
        print(f"  LoRA {_name(lora)}  strength {lora.strength:g}", flush=True)
        parsed = _read(lora)
        for component in COMPONENTS:
            layers = parsed.layers[component]
            for kind, count in parsed.not_applied[component].items():
                print(f"    {count} {kind} layer(s) of the {component}: a kind this app does not apply", flush=True)
            if component not in parts:
                if layers:
                    print(f"    {len(layers)} layer(s) for a {component}, which this model does not have", flush=True)
                continue
            if not layers:
                continue
            taken = missed = 0
            for name, layer in layers.items():
                why = why_not(layer)
                if why == "missing up or down":
                    continue
                weight = parts[component].get(name)
                if weight is None:
                    missed += 1
                    continue
                if why is None:
                    out, rest = delta_shape(layer)
                    # The same count of values and the same rows: a convolution's
                    # change is never laid over a weight of another kernel.
                    if weight.numel() != out * rest or weight.shape[0] != out:
                        why = f"shape mismatch (LoRA {out} x {rest}, the weight {tuple(weight.shape)})"
                if why is not None:
                    print(f"    {why} for '{name}': skipped", flush=True)
                    continue
                steps.setdefault((component, name), []).append((index, layer))
                taken += 1
            if missed:
                print(f"    {missed} unmatched {component} layer(s)", flush=True)
            print(f"    {taken} of {len(layers)} {component} layer(s) taken", flush=True)

    for (component, name), changes in steps.items():
        check_stop()
        weight = parts[component][name]
        total = weight.detach().to(torch.float32).reshape(weight.shape[0], -1).clone()
        for index, layer in changes:
            total += delta(layer, loras[index].strength, weight.device)
        fused = total.reshape(weight.shape).to(weight.dtype)
        if not bool(torch.isfinite(fused).all()):
            names = ", ".join(dict.fromkeys(_name(loras[index]) for index, _ in changes))
            raise BadInput(f"The LoRA {names} gives values that are not numbers in this model "
                           f"(the layer {name}): the image was not made. Try a lower strength, or another LoRA.")
        # Kept before the weight changes: a failure after it finds it.
        model.originals[(component, name)] = weight.detach().to("cpu", copy=True)
        weight.copy_(fused)
    if any(component != "unet" for component, _ in steps):
        model.texts.clear()
