# Ideas

Brainstorm, 2026-12-04. Nothing here is decided, designed or verified: these are things
that could be tried. Planned features are in `roadmap.md`, things to fix in `backlog.md`.
An idea moves to the roadmap once it is chosen.

## What the ideas are for

Guillaume's focus: control over the result, image quality, and an app that is pleasant to
use day to day. Speed is not the problem at the moment.

Starting point: Guillaume is not interested in writing prompts. Ideally the tool helps to
produce the prompt and makes sure prompt and settings are good.

Reactions so far:

- "Choose by looking" is interesting.
- A profile per model was already tried and is hard to maintain by hand.
- Not convinced by the LLM, but it might work.
- The aim is to experiment: ideas that can be tested cheaply come first.

Limit to keep in mind: nothing can tell that a prompt is good before generating. What is
possible: known-good defaults, checks for known-bad values, and cheap exploration.

## Settings that maintain themselves

- **Calibration by picking.** For a new model the app generates a grid (CFG x steps, one
  fixed prompt) and the best cell is clicked. That click is the model's settings; nobody
  types or looks up values.
- **Mining the gallery.** The images carry their generation data: the images kept
  against the images deleted tell which settings work for each model. The deletions
  are recorded since 2026-12-11 (`trash/deletions.jsonl` of the output folder, with each
  image's generation data).
- **Example images of the model.** Civitai publishes example images of a model with their
  generation data: "start from an example of this model" gives proven settings and a
  proven prompt at once. Needs a network call on a click (not discussed yet).
- **LoRA trigger words.** Many LoRA files carry their training tags in the file header;
  the safetensors are already inspected at import, so the app could propose the trigger
  words. To check: how many of the LoRAs in use have them.
- **Checks before generating.** A quiet warning for known-bad values: CFG too high, a
  LoRA's trigger word missing. (The size is already kept to what the family takes, and
  the card shows the token count.)

## Steering by looking

- **Evolve.** Four images; one is picked and four neighbours of it are shown. Neighbours
  come from noise blended with the picked seed, or from one prompt fragment swapped.
- **Draft, then develop.** Explore with fast rough images, re-run only the picked one at
  full quality. This is where the few-step LoRAs (built) become useful.
- **Style sheet.** The model renders one thumbnail per style snippet, once, unattended.
  A style is then picked by clicking a picture.
- **Sliders without words.** A "darker" / "more detailed" slider that moves the text
  embedding along a direction (embedding of "X, dark" minus embedding of "X").
- **Blend two images.** Interpolate between their seeds or their prompts and show the
  steps in between.
- **Surprise me.** Random draws from word lists; only what is liked is kept.
- **Read other people's images.** Drop an image made with a common tool and the app
  restores its prompt and settings (Reuse does it for the app's own images; `roadmap.md`,
  "Generation data: what is left").
- **Image to prompt.** A tagger (WD14, ready-made ONNX) turns a reference image into a
  starting prompt, useful for tag-style models and for img2img.

## A scorer of your own taste

A small model trained on the images kept and deleted, used to rank a batch: generate 16,
show the best 4. More believable than a generic aesthetic scorer, whose taste is
unreliable. Needs an image encoder and enough history.

## Prompt help

- **LLM with a narrower job.** A short idea is typed; the LLM only expands subject and
  scene; the app adds quality words and the negative prompt from fixed text. In QA pass 12
  the LLM never gave a useful negative.
- **LLM as a proposer.** It suggests ten options for one slot (clothing, lighting), shown
  as chips. A bad answer is one ignored chip, not a ruined prompt.
- **Constrained decoding.** Force valid JSON at the token level, so cut-off and invalid
  answers cannot happen.
- **A bigger or different model.** Part of the trouble may be a 3B model asked for strict
  JSON.
- **Builder without LLM.** Subject, style, lighting, framing picked from lists.
- **Wildcards in the prompt DSL.** `{red|blue} cape`, drawn per image in a batch.

These belong with "Revisit the LLM prompt enhancer" in the roadmap if one is chosen.

## Other features mentioned

- **Job queue and variations.** Several jobs queued, "8 seeds of this one", a grid sweeping
  one parameter.
- **Background removal.** Small ready-made ONNX model, transparent PNG out; pairs with
  captions.
- **In-app model download** from a URL, or pre-converted models, so that a new user never
  meets the Python import.
- **IP-Adapter.** Reference-image control. The UNet needs extra inputs, so every model
  is re-exported: expensive.
- **Textual inversion embeddings.** Medium: the token table is inside the graph.
- **Clip skip as a setting.** The app reads the text encoders' layer before the last one
  for every model ("clip skip 2" for SD 1.5, the usual reading for SDXL). A choice per
  model would be a field of the job, a control in Create and a line of the image's
  record. Left out of the engine's step 4 on 2026-12-18.

## Experiments that are cheap to run

Python or the headless harness on the CUDA box, no app code. None has been run.

1. **Seed neighbours.** Do blended-noise variants look like "the same image, slightly
   different" on our models?
2. **Draft and develop.** Does a 6-step draft predict the composition of the 30-step image
   with the same seed?
3. **Embedding sliders.** Does a direction give a clean, gradual change?
4. **Calibration grid.** On two or three models, is the best cell obvious at a glance, and
   does it differ per model?
5. **LLM comparison.** The 25 prompts of QA pass 12 on two or three models, failures
   counted.

1 and 2 tell whether "evolve" is worth building, so they would come first.
