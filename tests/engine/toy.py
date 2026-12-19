"""Toy models of the engine's format: the parts and the files of a real
model, a few hundred kB of seeded random weights. Their images mean nothing;
what they prove is the path of a job through the real loader, text encoding,
denoising loop and decode, on the processor, in seconds."""
import json
import os

import numpy as np

from engine.convert import checkpoint

VOCABULARY = 1000
BEGIN, END = VOCABULARY - 2, VOCABULARY - 1
TEXT_DIM = 32


def _text_config(projection: bool):
    from transformers import CLIPTextConfig
    return CLIPTextConfig(vocab_size=VOCABULARY, hidden_size=TEXT_DIM, intermediate_size=64,
                          num_attention_heads=4, num_hidden_layers=3, max_position_embeddings=77,
                          projection_dim=TEXT_DIM, bos_token_id=BEGIN, eos_token_id=END,
                          pad_token_id=END if not projection else 0)


def make(folder: str, family: str) -> str:
    """Writes a toy model of `family` ("sd15" | "sdxl") into `folder`, as the
    import's conversion leaves one, and returns the folder."""
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTextModelWithProjection

    torch.manual_seed(0)
    xl = family == "sdxl"
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(32, 64),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=2 * TEXT_DIM if xl else TEXT_DIM, attention_head_dim=8, norm_num_groups=8,
        **({"addition_embed_type": "text_time", "addition_time_embed_dim": 8,
            "projection_class_embeddings_input_dim": 6 * 8 + TEXT_DIM} if xl else {}))
    vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4, block_out_channels=(8, 8, 16, 16),
                        layers_per_block=1, latent_channels=4, norm_num_groups=4,
                        scaling_factor=0.13025 if xl else 0.18215)
    parts = {"unet": unet.half(), "vae": vae, "text_encoder": CLIPTextModel(_text_config(False))}
    if xl:
        parts["text_encoder_2"] = CLIPTextModelWithProjection(_text_config(True))
    os.makedirs(folder, exist_ok=True)
    for name, module in parts.items():
        module.save_pretrained(os.path.join(folder, name))
    checkpoint.write_model_json(folder, family)
    return folder


def poison_unet(folder: str) -> None:
    """Makes the UNet of a toy model give values that are not numbers."""
    from safetensors.torch import load_file, save_file
    path = os.path.join(folder, "unet", "diffusion_pytorch_model.safetensors")
    weights = load_file(path)
    weights["conv_out.bias"] = weights["conv_out.bias"] * float("nan")
    save_file(weights, path)


def chunk(words=(), second: bool = False) -> dict:
    """One chunk of a prompt as the app sends it: begin, the words' ids, end,
    then the padding (end-of-text; 0 in the second encoder's ids)."""
    ids = [BEGIN, *words, END]
    out = {"ids": ids + [END] * (77 - len(ids)), "weights": [1.0] * 77}
    if second:
        out["ids_2"] = ids + [0] * (77 - len(ids))
    return out


def write_noise(path: str, width: int, height: int, seed: int, blocks: int = 1, step_seed: int = 0) -> str:
    """The noise file of an image: the starting noise of `seed`, then
    `blocks` - 1 latents for the steps of a sampler that adds noise, which
    `step_seed` alone changes."""
    count = 4 * (height // 8) * (width // 8)
    values = [np.random.default_rng(seed).standard_normal(count),
              np.random.default_rng([seed, step_seed]).standard_normal(count * (blocks - 1))]
    np.concatenate(values).astype("<f4").tofile(path)
    return path


def write_source(path: str, width: int, height: int, seed: int) -> str:
    """The source image of an Edit as the app writes it: 8-bit RGB, no header."""
    np.random.default_rng(seed).integers(0, 256, width * height * 3, dtype=np.uint8).tofile(path)
    return path


def hires(mode: str, width: int, height: int, base=(64, 64), steps: int = 4, start_step: int = 2,
          upscaler: str = "", scale: int = 2, tile: int = 48, overlap: int = 8) -> dict:
    """The second pass of a job, as the app plans it: the first pass's result
    resized by one factor to cover width x height, what is over cut half on
    each side. In latent cells for the latent mode, in pixels for the others;
    with an `upscaler` (the mode "upscaler"), its result is what is resized."""
    unit = 8 if mode == "latent" else 1
    grown = scale if mode == "upscaler" else 1
    from_w, from_h, to_w, to_h = base[0] * grown // unit, base[1] * grown // unit, width // unit, height // unit
    resize_w, resize_h = to_w, to_h
    if to_w * from_h >= to_h * from_w:
        resize_h = -(-from_h * to_w // from_w)
    else:
        resize_w = -(-from_w * to_h // from_h)
    out = {"mode": mode, "width": width, "height": height, "resize_width": resize_w, "resize_height": resize_h,
           "left": (resize_w - to_w) // 2, "top": (resize_h - to_h) // 2, "steps": steps, "start_step": start_step}
    if mode == "upscaler":
        out["upscaler"] = tile_plan(upscaler, base[0], base[1], scale, tile, overlap)
    return out


def job(id: int, model_dir: str, folder: str, *, family: str = "sd15", width: int = 64, height: int = 64,
        steps: int = 3, seeds=(1,), name: str = "out", step_seed: int = 0, hires_seed: int = 0,
        **changes) -> dict:
    """A job with its noise files written in `folder`: with the noise of the
    steps it runs for a sampler that adds some. From a prompt alone unless
    `changes` gives a "source" and a "start_step"; with a "hires" (hires()),
    the noise of the second pass too, which `hires_seed` alone changes."""
    xl = family == "sdxl"
    noisy = changes.get("sampler") in ("euler_a", "lcm")
    blocks = steps - changes.get("start_step", 0) if noisy else 1
    images = [{"seed": seed,
               "noise": write_noise(os.path.join(folder, f"{name}_{id}_{seed}.noise"), width, height, seed,
                                    blocks, step_seed),
               "output": os.path.join(folder, f"{name}_{id}_{seed}.rgb")} for seed in seeds]
    second = changes.get("hires")
    if second:
        for image in images:
            image["hires_noise"] = write_noise(
                os.path.join(folder, f"{name}_{id}_{image['seed']}.hires.noise"), second["width"], second["height"],
                image["seed"] + 1000 + hires_seed, second["steps"] - second["start_step"] if noisy else 1, step_seed)
    message = {"type": "job", "id": id, "model_dir": model_dir, "width": width, "height": height,
               "steps": steps, "sampler": "dpmpp_2m", "schedule": "karras", "guidance": 7.0,
               "negative_guidance": 7.0, "cfg_rescale": 0.0, "crop_top": 0, "crop_left": 0,
               "prompt": [chunk((5, 6, 7), xl)], "negative": [chunk((), xl)], "loras": [], "images": images, "start_step": 0, "preview": False}
    message.update(changes)
    return message


def make_upscaler(path: str, scale: int = 2, seed: int = 0) -> str:
    """A toy upscaler file, as one of the app's: a compact Real-ESRGAN network
    of a few thousand seeded random weights, in safetensors."""
    import torch
    from safetensors.torch import save_file
    from spandrel.architectures.Compact import Compact

    torch.manual_seed(seed)
    network = Compact(num_in_ch=3, num_out_ch=3, num_feat=8, num_conv=2, upscale=scale, act_type="prelu")
    save_file(network.state_dict(), path)
    return path


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """upscale::tileStarts of the app."""
    if length <= tile:
        return [0]
    step = tile - min(max(overlap, 0), tile // 2)
    return [*range(0, length - tile, step), length - tile]


def tile_plan(model: str, width: int, height: int, scale: int, tile: int, overlap: int) -> dict:
    """An upscaler over an image of width x height, as the app plans it."""
    count = min(max(overlap * scale, 0), tile * scale // 2)
    return {"model": model, "scale": scale, "tile_width": min(tile, width), "tile_height": min(tile, height),
            "xs": tile_starts(width, tile, overlap), "ys": tile_starts(height, tile, overlap),
            "ramp": [(i + 1) / (count + 1) for i in range(count)], "on_cpu": False}


def upscale(id: int, model: str, folder: str, *, width: int = 40, height: int = 24, scale: int = 2, tile: int = 16,
            overlap: int = 4, seed: int = 1, name: str = "up", **changes) -> dict:
    """An upscale request as the app plans one, its image written in `folder`."""
    message = {"type": "upscale", "id": id,
               "input": write_source(os.path.join(folder, f"{name}_{id}.rgb"), width, height, seed),
               "width": width, "height": height, "output": os.path.join(folder, f"{name}_{id}.out.rgb"),
               **tile_plan(model, width, height, scale, tile, overlap)}
    message.update(changes)
    return message


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
