# Roadmap

Planned features and reworks. Things to fix or to look at are in `backlog.md`.

## Revisit the LLM prompt enhancer

Enhance does not give dependable results with the current model and prompt, so it is to
be thought over as a whole (model, system prompt, answer format, what the app does with
the answer) rather than patched finding by finding. Nothing is designed yet. What the
last QA pass showed is the starting point (QA pass 12, section A, build `0ca1c08`,
`shared_vm/qa-report-12/report.md`; docs/60_llm/prompt_transform.md). Four things, seen
on Windows with `llama32-abliterated`:

- 4 Enhances of about 25 failed: answer cut off before the JSON closed (twice), invalid
  JSON (`..display.", wearing a red cape }`), no JSON object at all. The fields are
  left unchanged and the status line says so; a second click usually works.
- The 50-word rule holds on a short prompt (29 to 48 words, and five Enhances of
  `a knight` stop growing at 48) but not on a prompt that is already enhanced: 87 words
  (547 characters) on the second Enhance of the ramen prompt, 91 with a typed
  "wearing a red cape", 71 on SD 1.5.
- Negatives. The model often answers with a sentence that mirrors the prompt ("A worn,
  tired knight, clad in tattered armor, with a dull, unresponsive steed by his side,
  ..."). The filter works on each comma-separated piece, so the pieces that pass are
  kept as fragments: "A worn, clad in tattered armor, with a dull, set against a
  bleak, gray-hued backdrop.", "barren forests, and a desolate, moonless lake.", "A
  poorly armored, poorly trained". Otherwise the field gets the fixed fallback list
  (ramen, lighthouse, portrait) or stays empty (fox: no `negative_prompt` key and no
  fallback). No answer gave defect tags of its own.
- SD 1.5 (dreamshaper_8) gets sentences, not tags.

Also seen once: the meaning changed ("a lighthouse at night" became "at dusk").
Not shown by the pass: that a new prompt drops the negatives of earlier answers (A4:
the old and the new negatives were the same fallback list); the hand-typed tag was
kept. Still true: words typed by hand that the model reworded are put back next to its
wording ("wearing a red cape" next to "deep crimson cape").

Smaller points to settle in the same rework:

- A `negative_prompt:` label inside the prompt string is covered by the domain tests but
  was not seen with the real LLM. (An extra JSON key was seen in QA pass 12, A6, and
  ignored as intended.)
- The prompt dump of Enhance goes to the log as lines without a timestamp.

## SDXL hires without the 12 GB ceiling (tiled VAE, VRAM-aware limits)

SDXL hires at 1.5× (1536px) OOMs the VAE decode on a ~12 GB card — in-app the UNet session's
CUDA arena stays resident, leaving no room for the mid-block self-attention buffer (O(N²),
~2.7 GB at 1536px). Today the user gets a clear "out of GPU memory" error only *after* sitting
through the (slow, high-res) hires denoise. Improve the UX: surface the VRAM limitation in the
SettingsPanel hires controls (e.g. a note that high scales need lots of VRAM, or a soft cap
derived from detected VRAM), so the failure is explained up front rather than discovered
mid-run. The heavier structural fix — tiled VAE decode (`VaeDecodeStrategy` stub in `SdVae.cpp`)
so large decodes never allocate one giant attention buffer — would remove the ceiling entirely;
pair it with the arena-shrinkage option (release the UNet arena before decode) if pursued.
The same decode already spills at 1024 without hires (QA pass 5, D1: 5.5 GB of shared GPU
memory during the 7.6 s decode, dedicated peak 11,958 of 12,282 MiB).
In Pixel mode at 1.5× the failure is in the VAE *encoder* (QA pass 12, H6:
`/encoder/mid_block/attentions.0/Softmax`, a 2.7 GB request, about 19 s after the first
pass and before any second-pass step), so tiling has to cover the encode as well. The app
survives it: the error text is the expected one, and generating, changing model, Enhance
and closing all work afterwards (twice).

## FLUX.2 klein 4B support (undecided, spike first)

New base models have left the SD1.5/SDXL architecture; klein 4B (Apache 2.0, 4-step distilled)
is the forward-looking candidate that could fit the ~12 GB card. Qwen-Image (~27B) and klein 9B
(non-commercial, too big) are ruled out. Not a new `ModelType` branch: needs a separate pipeline
path (Qwen tokenizer, Qwen3 text encoder as feature extractor → `prompt_embeds[1,512,7680]`,
flow-matching sampler, 32-ch latent + patchify/position ids, no CFG pair so the negative prompt
is inert). LoRA, hires fix, img2img and prompt weighting do not carry over.

- Spike (~1 day, Python ORT on the CUDA box): run a community ONNX export
  (e.g. `hlhc/FLUX.2-klein-4B-onnx`, `-int4`, `julienkay/FLUX.2-klein-4B-onnx`); measure peak
  VRAM and s/image. Open questions: is int8 `MatMulNBits` fast on CUDA vs fp16; does
  load-encoder → release → load-transformer work; is an ORT upgrade needed (one export pins
  1.30, we build against 1.24.4).
- If the spike passes: txt2img-only integration, rough estimate 2–3 weeks.
- No prompt refusals when run locally (filters live in BFL's reference repo, not the weights),
  but NSFW-filtered training data means some content renders weakly.
- Design the spike so a second transformer model is cheap: Anima (below) needs the same
  skeleton (transformer instead of UNet, flow-matching sampler, a large text encoder loaded
  then released).

## New model candidates (surveyed 2026-12-03, from web sources, nothing run)

The ~12 GB card and the SD-shaped pipeline (CLIP + UNet + VAE) decide almost everything.

- **Illustrious XL** (SDXL fine-tune, anime / illustration): do first. v0.1 to v2.0 should
  import through the existing SDXL import, with LoRA, hires and img2img carried over; first
  step is to import a v1.0 or v2.0 checkpoint and look at the result, no code. To check:
  tag-style prompts in `PromptCompiler`. v3.0 / v3.5 are v-prediction, which the scheduler
  does not have, and seem to sit behind a paid unlock. Licence unclear (the paper says
  research / non-commercial, re-uploads claim otherwise).
- **Anima** (CircleStone Labs, 2B transformer derived from NVIDIA Cosmos-Predict2, anime
  focus): second spike candidate next to klein 4B, the only new-architecture model of the
  list small enough for the card (no VRAM figure found). No ONNX export found, so the export
  would be ours. Weights are non-commercial, generated images may be used commercially.
- Ruled out for now, too big for 12 GB and / or non-commercial: FLUX.2 klein 9B base
  (~29 GB, FLUX non-commercial licence), Qwen-Image 2.1 (7B + Qwen3-VL 8B encoder, research
  licence), Krea 2 (12B, community licence), MiniMax H3-Image (33B; H3 itself is a video
  model).

## Animated output (GIF): an image that moves

Goal (Guillaume, 2026-12-04): real motion, like the animated examples shown on model pages.
The technical route is open. Two candidates:

1. AnimateDiff on SD 1.5: a motion module inside the UNet, 16 frames denoised together,
   about 2 s at 512px, works with SD 1.5 checkpoints and their LoRAs. No ready ONNX export
   found, so the UNet + motion module export would be ours. SDXL variants exist but were not
   looked at.
2. Image-to-video model (animate an existing image, any source model): best quality, but
   a large video model and a whole new pipeline, same size problem as the big image models.

First step is a spike (Python on the CUDA box): AnimateDiff export feasibility and VRAM for
16 frames on 12 GB; if it does not fit or looks poor, survey the small image-to-video models.

Needed whatever the route: an animation writer and an animated viewer in `ResultPanel` and
the gallery (which scans `.png` / `.jpg` only today). Consider animated WebP next to GIF:
GIF is limited to 256 colours and smooth gradients will band.

Not the goal, but nearly free once the writer and viewer exist: a process animation (a
frame every N denoising steps, or an interpolation between two seeds or prompts).

## Caption: text on an image or GIF (nothing designed yet)

Add a line of text (a name, a title) on a generated image, and on an animation once those
exist. No model involved: the text is drawn with SFML and the result saved. To settle:

- Where it is entered: an action on the image shown in `ResultPanel`, like Edit.
- Controls: position, font, size, colour, outline or band behind the text for legibility.
- Saving: a new file next to the original (naming through `OutputGallery`), never over it.
- Animations: the same text on every frame, so this part waits for the animation writer.
