"""
Train a LoRA on a folder of images, for an SDXL checkpoint.

    python train_lora.py --checkpoint model.safetensors --images DIR \
                         --output my_lora.safetensors [--trigger WORD]
                         [--image-list FILE] [--steps N]

DIR holds the images and, beside each, a .txt with its caption; with
--image-list, only the images that file names are trained on. The result is a
Kohya-format file, the kind the app applies,
written at the end of every epoch (`my_lora-000001.safetensors`, ...; the last
epoch is `my_lora.safetensors`).

The length is given one of two ways. --repeats and --epochs (the default, 10
and 10): each image is seen `repeats` times an epoch, so the run is as long as
the images are many. --steps N: the run is N steps whatever the number of
images, in shuffled passes through them, and ten files are written, evenly
spaced (the app's way).

It needs the CUDA state of the import's Python environment
(docs/import.md, "The two states") and an NVIDIA card.

What it does, and the settings it starts from, are those of the experiment of
2026-12-09 (roadmap.md at f79a66f, "Training a LoRA", step 1): rank 16, alpha 8, the UNet
only, every linear layer of its transformer blocks, batch 1, learning rate 1e-4
constant, squared error on the noise, bf16 with gradient checkpointing. The
rules that need no model are in lora_train_rules.py.

Not done here: SD 1.5, a model that predicts v, the text encoders, convolution
layers (LoCon), carrying on an interrupted run.

Protocol (stdout, the import's):
    PROGRESS:loading | caching | training:<step>/<total> | saved:<file> | done
    ERROR:<message>
"""
import export_console  # noqa: F401  (console encoding; first, as in every script)

import argparse
import gc
import math
import os
import random
import sys
import time

import lora_train_rules as rules
from lora_train_rules import TrainingInputError


class Arguments(argparse.ArgumentParser):
    """A bad command line is said on one ERROR: line, as every other failure
    (the app shows that line), before argparse's own usage text and exit code 2."""

    def error(self, message):
        print(f"ERROR:{message}", flush=True)
        super().error(message)


def parse_args(argv=None):
    p = Arguments(description="Train a LoRA for an SDXL checkpoint")
    p.add_argument("--checkpoint", required=True, help="The model's .safetensors file")
    p.add_argument("--images", required=True, help="Folder of images, each with a .txt caption")
    p.add_argument("--image-list", default="",
                   help="A text file naming the images of the folder to train on, one file name "
                        "a line (default: every image of the folder)")
    p.add_argument("--output", required=True, help="The LoRA file to write (.safetensors)")
    p.add_argument("--trigger", default="", help="Trigger word: put first in a caption that lacks it")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=8.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--repeats", type=int, default=10, help="Times each image is seen in an epoch")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=0,
                   help="The length as a number of steps, with ten files evenly spaced "
                        "(0: the length is --repeats and --epochs)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0,
                   help="Stop after this many steps and write the file (0: the whole run)")
    args = p.parse_args(argv)
    if args.rank < 1 or args.alpha <= 0 or args.lr <= 0 or args.repeats < 1 or args.epochs < 1:
        p.error("--rank, --alpha, --lr, --repeats and --epochs must be positive")
    if args.steps < 0 or args.max_steps < 0:
        p.error("--steps and --max-steps cannot be negative")
    if args.steps > 0 and args.max_steps > 0:
        p.error("--steps is the length already: --max-steps goes with --repeats and --epochs")
    if not args.output.lower().endswith(".safetensors"):
        p.error("--output must be a .safetensors file")
    return args


def log(message: str) -> None:
    print(message, flush=True)


def progress(what: str) -> None:
    print(f"PROGRESS:{what}", flush=True)


# ── the model ─────────────────────────────────────────────────────────────────

def load_pipeline(checkpoint: str):
    """The checkpoint in half precision, on the processor's side.

    Half precision, and each model built empty and filled from the file
    (low_cpu_mem_usage): built the exports' way, the UNet alone is a float32
    copy of about 10 GB before its weights go in, and the load took about 18 GB
    of system memory (first run on Windows, 2026-12-09).
    """
    import torch
    from diffusers import StableDiffusionXLPipeline
    from export_env import (_patch_hf_hub_symlink_fallback, assert_no_meta_tensors,
                            load_single_file_pipeline)

    _patch_hf_hub_symlink_fallback()
    # No bar while the parts load: its redraws land in the middle of the lines
    # the app shows, with block characters its font does not have.
    from diffusers.utils import logging as diffusers_logging
    diffusers_logging.disable_progress_bar()
    # low_cpu_mem_usage: each model is built empty and filled from the file. The
    # loader's default builds the UNet and the VAE with real float32 weights
    # first: about 18 GB of system memory for a few seconds, against about 7 GB
    # this way (measured on Windows, 2026-12-09). The exports keep the default.
    pipe = load_single_file_pipeline(StableDiffusionXLPipeline, checkpoint,
                                     torch_dtype=torch.float16, low_cpu_mem_usage=True)
    for name in ("text_encoder", "text_encoder_2", "unet", "vae"):
        assert_no_meta_tensors(getattr(pipe, name), name)
    prediction = pipe.scheduler.config.get("prediction_type", "epsilon")
    if prediction != "epsilon":
        raise TrainingInputError(
            f"this model predicts '{prediction}', and only a model that predicts the noise "
            "(epsilon) can be trained for now")
    return pipe


def encode_captions(pipe, captions: list[str], device):
    """[(text embeddings, pooled embedding)] of each caption, on the card."""
    import torch

    # float32: the encoders run once per caption, and half precision buys nothing here.
    pipe.text_encoder.to(device, dtype=torch.float32)
    pipe.text_encoder_2.to(device, dtype=torch.float32)
    encoded = {}
    with torch.no_grad():
        for caption in captions:
            if caption in encoded:
                continue
            embeds, _, pooled, _ = pipe.encode_prompt(
                prompt=caption, device=device, num_images_per_prompt=1,
                do_classifier_free_guidance=False)
            encoded[caption] = (embeds.float(), pooled.float())
    return [encoded[c] for c in captions]


def encode_images(pipe, files: list[str], device, seed: int):
    """[(latent, time ids)] of each image, on the card.

    The VAE runs in float32: the SDXL one gives NaN in half precision. The latent
    is drawn once per image, as a cache on disk would hold it.
    """
    import numpy as np
    import torch
    from PIL import Image

    vae = pipe.vae.to(device, dtype=torch.float32)
    scaling = float(vae.config.scaling_factor)
    generator = torch.Generator(device=device).manual_seed(seed)
    out = []
    with torch.no_grad():
        for file in files:
            with Image.open(file) as opened:
                image = opened.convert("RGB")
            original = image.size                                   # (w, h)
            resized, trained = rules.train_size(*original)
            left, top = rules.crop_origin(resized, trained)
            if resized != original:
                image = image.resize(resized, Image.LANCZOS)
            image = image.crop((left, top, left + trained[0], top + trained[1]))
            pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1.0)
            pixels = pixels.permute(2, 0, 1).unsqueeze(0).to(device)
            latent = vae.encode(pixels).latent_dist.sample(generator) * scaling
            if not torch.isfinite(latent).all():
                raise RuntimeError(f"the VAE gave NaN for {os.path.basename(file)}")
            # SDXL's size conditioning: original (h, w), crop (top, left), trained (h, w).
            time_ids = torch.tensor([[original[1], original[0], top, left, trained[1], trained[0]]],
                                    dtype=torch.float32, device=device)
            out.append((latent, time_ids))
            log(f"  {os.path.basename(file)}: {original[0]}x{original[1]} -> "
                f"{trained[0]}x{trained[1]}")
    return out


# ── the LoRA ──────────────────────────────────────────────────────────────────

def add_lora(unet, rank: int, alpha: float, device):
    """Put a LoRA beside every linear layer of the UNet's transformer blocks.

    Returns {name in the file: the layer}. The base layer keeps its weights and
    is not trained; the LoRA's two matrices are float32 and start as kohya's do
    (down: Kaiming, up: zero, so the first step changes nothing in the image).
    """
    import torch

    class LoraLinear(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.down = torch.nn.Linear(base.in_features, rank, bias=False)
            self.up = torch.nn.Linear(rank, base.out_features, bias=False)
            torch.nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
            torch.nn.init.zeros_(self.up.weight)
            self.scale = alpha / rank

        def forward(self, x, *args, **kwargs):
            return self.base(x) + self.up(self.down(x)) * self.scale

    targets = []
    for block_path, block in unet.named_modules():
        if block.__class__.__name__ != rules.TARGET_BLOCK_CLASS:
            continue
        for path, module in block.named_modules():
            if isinstance(module, torch.nn.Linear):
                targets.append(f"{block_path}.{path}")

    layers = {}
    for path in targets:
        parent_path, _, child = path.rpartition(".")
        parent = unet.get_submodule(parent_path)
        lora = LoraLinear(getattr(parent, child)).to(device)
        setattr(parent, child, lora)       # a number as a name is an item of a list
        layers[rules.ldm_layer_name(path)] = lora
    if len(layers) != len(targets):
        raise RuntimeError("two layers of the UNet have the same name in the file")
    if not layers:
        raise RuntimeError("no layer to train was found in the UNet")
    return layers


def save_lora(layers, path: str, alpha: float, metadata: dict) -> None:
    """The Kohya file, half precision. Written beside itself first and renamed:
    the app lists the LoRA folder, and must never see half a file."""
    import torch
    from safetensors.torch import save_file

    tensors = {}
    for name, lora in layers.items():
        tensors[name + ".lora_down.weight"] = lora.down.weight.detach().to("cpu", torch.float16)
        tensors[name + ".lora_up.weight"] = lora.up.weight.detach().to("cpu", torch.float16)
        tensors[name + ".alpha"] = torch.tensor(alpha, dtype=torch.float16)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    partial = path + ".partial"
    save_file(tensors, partial, metadata=metadata)
    os.replace(partial, path)


# ── the run ───────────────────────────────────────────────────────────────────

def train(args) -> None:
    import torch

    if not os.path.isfile(args.checkpoint):
        raise TrainingInputError(f"no such file: {args.checkpoint}")
    from import_model import detect_arch
    arch = detect_arch(args.checkpoint)
    if arch != "sdxl":
        raise TrainingInputError(
            f"this checkpoint is {'SD 1.5' if arch == 'sd15' else 'of an unknown kind'}: "
            "only an SDXL model can be trained for now")
    only = rules.read_image_list(args.image_list) if args.image_list else None
    pairs = rules.list_pairs(args.images, only)
    files = [f for f, _ in pairs]
    captions = [rules.with_trigger(c, args.trigger) for _, c in pairs]
    if not torch.cuda.is_available():
        raise TrainingInputError(
            "training needs an NVIDIA card and the CUDA state of the Python environment "
            "(this torch sees no card)")
    device = torch.device("cuda")
    if args.steps > 0:
        # A number of steps: passes through the images, each in a new order.
        repeats = 1
        save_at = rules.spaced_ends(args.steps)
        steps_total = args.steps
        seen = rules.times_seen(steps_total, len(pairs))
        log(f"{len(pairs)} images, {steps_total} steps: each image is seen about "
            f"{seen} {'time' if seen == 1 else 'times'}, {len(save_at)} files")
    else:
        repeats = args.repeats
        save_at = rules.epoch_ends(len(pairs), args.repeats, args.epochs, args.max_steps)
        steps_total = save_at[-1]
        log(f"{len(pairs)} images x {args.repeats} repeats x {args.epochs} epochs: {steps_total} steps"
            + (" (cut short by --max-steps)" if args.max_steps > 0 else ""))
    log(f"Card: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")

    # The LoRA's starting weights are drawn from torch's own generator: without
    # this, two runs with the same --seed started from different weights.
    # The seed fixes the order of the images, the noise, the timesteps and the
    # LoRA's starting weights. Two runs with the same seed still do not give the
    # same file: the card's arithmetic is not repeatable to the bit (10 steps end
    # 0.4 % apart in the down matrices); which operation is not known.
    torch.manual_seed(args.seed)

    t_start = time.time()
    progress("loading")
    pipe = load_pipeline(args.checkpoint)
    from diffusers import DDPMScheduler
    schedule = DDPMScheduler.from_config(pipe.scheduler.config)
    alphas_cumprod = schedule.alphas_cumprod.to(device, torch.float32)
    train_timesteps = int(schedule.config.num_train_timesteps)
    log(f"Loaded in {time.time() - t_start:.0f} s")

    progress("caching")
    text = encode_captions(pipe, captions, device)
    pipe.text_encoder = pipe.text_encoder_2 = None
    gc.collect()
    torch.cuda.empty_cache()
    images = encode_images(pipe, files, device, args.seed)
    unet = pipe.unet
    pipe.vae = None
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # The UNet: frozen, bf16 on the card, recomputing its activations on the way
    # back instead of keeping them (gradient checkpointing).
    unet.requires_grad_(False)
    unet.to(device, dtype=torch.bfloat16)
    unet.enable_gradient_checkpointing()
    unet.train()
    layers = add_lora(unet, args.rank, args.alpha, device)
    params = [p for lora in layers.values() for p in (lora.down.weight, lora.up.weight)]
    log(f"{len(layers)} layers, {sum(p.numel() for p in params):,} numbers to train")
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    order_rng = random.Random(args.seed)
    noise_gen = torch.Generator(device=device).manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    step = 0
    recent = []
    t_train = time.time()

    def save(epoch: int, last: bool) -> None:
        path = rules.epoch_file(args.output, epoch, last)
        save_lora(layers, path, args.alpha, rules.header_metadata(
            trigger=args.trigger, rank=args.rank, alpha=args.alpha, checkpoint=args.checkpoint,
            learning_rate=args.lr, images=len(pairs), repeats=repeats, epoch=epoch,
            steps=step, seed=args.seed))
        progress(f"saved:{path}")

    # One shuffle is an epoch of --repeats and --epochs (every image `repeats`
    # times), or one pass through the images of --steps. A file is written
    # after each step of `save_at`; its number is called the epoch either way.
    epoch = 1
    while step < steps_total:
        order = [i for i in range(len(pairs)) for _ in range(repeats)]
        order_rng.shuffle(order)
        for index in order:
            latent, time_ids = images[index]
            embeds, pooled = text[index]
            noise = torch.randn(latent.shape, generator=noise_gen, device=device)
            t = torch.randint(0, train_timesteps, (1,), generator=noise_gen, device=device)
            a = alphas_cumprod[t].view(1, 1, 1, 1)
            noisy = a.sqrt() * latent + (1.0 - a).sqrt() * noise
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predicted = unet(noisy, t, encoder_hidden_states=embeds,
                                 added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}).sample
            loss = torch.nn.functional.mse_loss(predicted.float(), noise)
            if not torch.isfinite(loss):
                raise RuntimeError(f"the loss is not a number at step {step + 1}: the training is stopped")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            recent.append(loss.item())
            progress(f"training:{step}/{steps_total}")
            if step % 50 == 0 or step == steps_total:
                elapsed = time.time() - t_train
                log(f"step {step}/{steps_total}  epoch {epoch}  loss {sum(recent) / len(recent):.4f}"
                    f"  {elapsed / step:.2f} s/step")
                recent.clear()
            if step == save_at[epoch - 1]:
                save(epoch, step >= steps_total)
                epoch += 1
            if step >= steps_total:
                break

    peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
    reserved = torch.cuda.max_memory_reserved() / (1024 * 1024)
    log(f"Trained in {time.time() - t_train:.0f} s ({time.time() - t_start:.0f} s with the loading); "
        f"card: {peak:,.0f} MiB at the peak, {reserved:,.0f} MiB reserved by torch")
    progress("done")


if __name__ == "__main__":
    try:
        train(parse_args())
    except TrainingInputError as e:
        print(f"ERROR:{e}", flush=True)
        sys.exit(1)
    except KeyboardInterrupt:
        print("ERROR:Training cancelled.", flush=True)
        sys.exit(1)
    except Exception as e:
        # One clean line for whoever reads the protocol, the traceback on stderr.
        import traceback
        msg = str(e).replace("\n", " ").strip() or e.__class__.__name__
        if "out of memory" in msg.lower():
            msg = "the graphics card ran out of memory: close what else uses it and start again"
        print(f"ERROR:{msg}", flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
