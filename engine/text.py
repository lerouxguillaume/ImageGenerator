"""The prompt's chunks through the text encoders. The chunks come cut,
tokenised and padded from the app; the engine has no tokenizer.

No padding mask is given to an encoder: Stable Diffusion runs CLIP without
one, and the UNet was trained on those embeddings (a mask made every image
brownish and harsh). The padding ids are the app's: end-of-text for CLIP-L,
0 for SDXL's second encoder, which is why a chunk carries that encoder's ids
apart (`ids_2`).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .failures import BadInput
from .messages import Chunk
from .model import Model


@dataclass
class Text:
    hidden: torch.Tensor            # (1, 77 x chunks, dim), in the UNet's precision
    pooled: torch.Tensor | None     # SDXL: (1, 1280), of the first chunk


def _ids(ids: tuple[int, ...], encoder, device: torch.device) -> torch.Tensor:
    vocabulary = encoder.config.vocab_size
    if max(ids) >= vocabulary:
        raise BadInput(f"A token id is {max(ids)}; this model's vocabulary has {vocabulary}.")
    return torch.tensor([ids], dtype=torch.long, device=device)


def check_chunks(chunks: tuple[Chunk, ...]) -> None:
    """What the engine cannot do yet with a prompt (roadmap_engine.md, step 4)."""
    if any(w != 1.0 for chunk in chunks for w in chunk.weights):
        raise BadInput("A prompt with weights, \"(word:1.2)\", is not built in the engine yet.")


def _final_norm(encoder):
    # transformers 5.6 and later: the text model is no longer nested.
    return getattr(encoder, "text_model", encoder).final_layer_norm


def encode(model: Model, chunks: tuple[Chunk, ...]) -> Text:
    """Each chunk through the encoder on its own, the results put end to end.

    SD 1.5: the hidden state before the last layer, through the final layer
    norm (what the app has always fed its UNet). SDXL: the same state of both
    encoders, without the norm, side by side; and the second one's pooled text.
    """
    check_chunks(chunks)
    device = model.device
    hidden, pooled = [], None
    for chunk in chunks:
        first = model.text_encoder(input_ids=_ids(chunk.ids, model.text_encoder, device),
                                   output_hidden_states=True)
        if model.family == "sd15":
            hidden.append(_final_norm(model.text_encoder)(first.hidden_states[-2]))
            continue
        if chunk.ids_2 is None:
            raise BadInput("A chunk of the prompt has no ids for this model's second text encoder.")
        second = model.text_encoder_2(input_ids=_ids(chunk.ids_2, model.text_encoder_2, device),
                                      output_hidden_states=True)
        hidden.append(torch.cat([first.hidden_states[-2].float(), second.hidden_states[-2].float()], dim=-1))
        if pooled is None:
            pooled = second.text_embeds
    dtype = model.unet.dtype
    return Text(torch.cat(hidden, dim=1).to(dtype), None if pooled is None else pooled.to(dtype))
