"""The prompt's chunks through the text encoders. The chunks come cut,
tokenised and padded from the app; the engine has no tokenizer.

No padding mask is given to an encoder: Stable Diffusion runs CLIP without
one, and the UNet was trained on those embeddings (a mask made every image
brownish and harsh). The padding ids are the app's: end-of-text for CLIP-L,
0 for SDXL's second encoder, which is why a chunk carries that encoder's ids
apart (`ids_2`).
"""
from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from . import device as devices
from .failures import BadInput
from .messages import Chunk
from .model import Model


# How many encoded texts a model keeps: the ones used last. One chunk of SDXL
# is 0.3 MB on the card in fp16, so this is a few MB.
KEPT = 16


@dataclass
class Text:
    hidden: torch.Tensor            # (1, 77 x chunks, dim), in the UNet's precision
    pooled: torch.Tensor | None     # SDXL: (1, 1280), of the first chunk


def _ids(ids: tuple[int, ...], encoder, device: torch.device) -> torch.Tensor:
    vocabulary = encoder.config.vocab_size
    if max(ids) >= vocabulary:
        raise BadInput(f"A token id is {max(ids)}; this model's vocabulary has {vocabulary}.")
    return torch.tensor([ids], dtype=torch.long, device=device)


def _weighted(hidden: torch.Tensor, chunk: Chunk) -> torch.Tensor:
    """The chunk's encoded tokens, each multiplied by its weight: "(word:1.2)"
    makes the tokens of the word 1.2 times as large, and nothing else is
    corrected (no mean brought back), as the app has always done. In fp32:
    the cast to the UNet's precision comes after. A weight of 1 changes no bit.
    """
    weights = torch.tensor(chunk.weights, dtype=torch.float32, device=hidden.device)
    return hidden.float() * weights[None, :, None]


def _final_norm(encoder):
    # transformers 5.6 and later: the text model is no longer nested.
    return getattr(encoder, "text_model", encoder).final_layer_norm


@contextmanager
def encoders_ready(model: Model) -> Iterator[None]:
    """The text encoders on the device for the texts of one run, then back
    where they wait (model.text_rests_off_device). Nothing to do for a model
    whose encoders stay."""
    if not model.text_rests_off_device:
        yield
        return
    t0 = time.perf_counter()
    try:
        for encoder in model.text_encoders:
            encoder.to(model.device)
        yield
    finally:
        for encoder in model.text_encoders:
            encoder.to("cpu")
        devices.empty_cache(model.device)
        print(f"Text encoders on the {model.device.type} and back in {time.perf_counter() - t0:.1f}s", flush=True)


def encode_all(model: Model, texts: Sequence[tuple[Chunk, ...]]) -> tuple[list[Text], int]:
    """The texts of one run, encoded, and how many of them had to be: one the
    model encoded before is taken as it was (model.texts), and the encoders
    come to the device only when a text is missing. For SDXL on a card that
    crossing is seconds, the encoding a fraction of one.

    A text is known by its chunks as the app sent them, ids and weights: the
    same ones through the same model are the same numbers, so a kept text is the encoded one
    bit for bit. The day the engine applies a LoRA (roadmap_engine.md, step
    4), one that changes the text encoders changes the result: the LoRAs and
    their strengths then belong in the key, or model.texts is emptied when
    they change.
    """
    missing = [chunks for chunks in dict.fromkeys(texts) if chunks not in model.texts]
    if missing:
        with encoders_ready(model):
            for chunks in missing:
                model.texts[chunks] = encode(model, chunks)
    for chunks in texts:
        model.texts.move_to_end(chunks)
    out = [model.texts[chunks] for chunks in texts]
    # After the run's own are read: a run of more texts than are kept has them all.
    while len(model.texts) > KEPT:
        model.texts.popitem(last=False)
    return out, len(missing)


def encode(model: Model, chunks: tuple[Chunk, ...]) -> Text:
    """Each chunk through the encoder on its own, the results put end to end.

    SD 1.5: the hidden state before the last layer, through the final layer
    norm (what the app has always fed its UNet). SDXL: the same state of both
    encoders, without the norm, side by side; and the second one's pooled
    text, which no weight changes. The weights are applied to what the
    encoders give, the same ones to both encoders' halves.
    """
    device = model.device
    hidden, pooled = [], None
    for chunk in chunks:
        first = model.text_encoder(input_ids=_ids(chunk.ids, model.text_encoder, device),
                                   output_hidden_states=True)
        if model.family == "sd15":
            hidden.append(_weighted(_final_norm(model.text_encoder)(first.hidden_states[-2]), chunk))
            continue
        if chunk.ids_2 is None:
            raise BadInput("A chunk of the prompt has no ids for this model's second text encoder.")
        second = model.text_encoder_2(input_ids=_ids(chunk.ids_2, model.text_encoder_2, device),
                                      output_hidden_states=True)
        both = torch.cat([first.hidden_states[-2].float(), second.hidden_states[-2].float()], dim=-1)
        hidden.append(_weighted(both, chunk))
        if pooled is None:
            pooled = second.text_embeds
    dtype = model.unet.dtype
    return Text(torch.cat(hidden, dim=1).to(dtype), None if pooled is None else pooled.to(dtype))
