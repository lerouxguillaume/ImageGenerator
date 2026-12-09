# Roadmap

Planned features and reworks: only what is not built yet. Things to fix or to look at
are in `backlog.md`, things built but not checked yet in `qa.md`. Ideas that are not
decided yet are in `ideas.md`. What is built is described in `docs/`.

The sections are in no order of priority. Where a feature is partly built, one line
says what exists and the rest is what is left. The experiments on reusable characters
are trials, not planned features.

## ControlNet: what is left

Built on SD 1.5 and SDXL for edges, pose and depth, in the window and headless, with
the import of a ControlNet file (docs/10_pipeline/controlnet.md, detection.md).

- Tile and inpaint ControlNets, for hires and inpainting (the inpaint one is level 2 of
  "The join" under "Inpainting and outpainting" below).
- Not proven: the old static SDXL exports (dynamo), which do not keep the block
  structure in their names.
- For SDXL, mid-size ControlNets are the direction to look at: the full-size ones fill
  a 12 GB card (Guillaume's concern, 2026-12-04: that depth and pose do not make memory
  use grow).

## Hands on a pose

The detector already gives the
21 points of each hand, and `--control-pose-hands` draws them in a headless run, but
the card has no switch for it and the drawing is not right yet: at the thickness used
from 1000 pixels the dots hide most of the lines, unlike the reference drawing.

- To do: the drawing compared with the reference at each thickness, then a "Hands"
  switch on the card (the card's settings and the generation data already hold it).
- To find out: whether the pose ControlNets in use follow drawn hands at all (the SD 1.5
  openpose one was trained with them; the SDXL one is to check), and whether it helps
  or harms when the hands are small in the image.

## A pose detector for drawn characters

DWPose is trained on photos: on seven anime panels its person model
found somebody in one, and the joints were then looked for in the whole image as one
person, which is right only when one figure fills the frame. Legs under a cloak come
out wrong.

- To find: a pose model trained on drawings, in ONNX or exportable, with a licence
  that allows the use. A download is Guillaume's decision.
- The layer takes it as one more folder in `detectors/` when its outputs are in a
  format already read (`yolox`, `simcc`); another format is one more decoder in
  `src/detect/`. The card already lets the user choose among several pose detectors.
- To decide by looking: the same panels through both detectors, side by side.

## Live preview: a sharper picture

Built with a fixed matrix per family, no model (docs/10_pipeline/live_preview.md).

- If wanted: a tiny VAE (TAESD) for a sharper picture.
- On SDXL the colours of the preview are greyer than the final image, the composition
  is right (QA pass 14): the fixed matrix of that family to look at, or TAESD above.
- The frames kept as a process animation: with "Animated output" below.

## Generation data: what is left

Each PNG records what made it; Info shows it and Reuse puts it back
(docs/10_pipeline/generation_data.md). Decided with it: our own JSON record plus the
`parameters` text other tools read; no database for now, the file is the only record.

- Reuse restores the seed with the lock on (Guillaume, 2026-12-04). Set aside for now: a
  "this seed for the next image only, then random" state, which would need a third seed
  state next to locked / unlocked.
- Reuse on an image made with Edit restores prompt and settings only. Re-entering Edit on
  the source image (which may be gone) is a separate piece.
- Info on a hires image made with "Upscaler on the processor" does not say it ran on
  the processor (QA pass 17): to record and show.
- Drop an image on the window; read the `parameters` text of images made by other tools.
- Gallery search, variations and a job queue would build on the record.

If a database comes later (Guillaume was considering one): the PNG stays the source of
truth (it survives a copy, a move, a delete outside the app) and the database is an index
rebuilt from the files, for search and filters over many images. The gallery is a flat
scan today (`OutputGallery`); a database only pays once that scan or the search is too
slow.

## Inpainting and outpainting: what is left

Built: a painted mask, its fills and soft edge, an Edit at the size of its source, an
image extended on its sides (docs/10_pipeline/inpainting.md).

- "Only the masked area" at full resolution (crop, generate, paste back). Today a small
  area (a face of 60 px) comes out soft, and a new subject in an empty area is cut at
  the edge of the area whatever the fill (wishlist no. 16). The detailer already does
  this for a face (`src/detail/`).
- An extension run on a crop (asked 2026-12-06, nothing designed): the fix for what the
  whole canvas cannot do. Today what is asked is cut down to the family's largest size
  (QA pass 16, D3: 512 px asked on the right and below a 1024 × 1024 SDXL image, 192 and
  256 given), an image already at that size cannot be extended, and the large canvas
  is what makes the run slow on 12 GB (`backlog.md`). Instead: a window of the model's
  size laid over the edge, part source and part new, run on its own and laid back, as
  Fooocus, InvokeAI and the ComfyUI workflows do and as the detailer already does for a
  face (`src/detail/`: regions, a pipeline run on an image in memory, the paste back).
  A wide side is made of several windows, each continuing the one before. It is the
  mechanism of "only the masked area" above: one piece of work for both. His use today
  is one side at a time. To design: the overlap between windows, what each window is
  told (the same prompt for all), the final size with no limit but the file's.
- Outpainting, if wanted: a drawing of the enlarged canvas in the result panel, an
  amount per side.
- Known limit of the method: seams and weaker coherence than a real inpainting model at
  high denoise; at high strength the new content does not always continue what is next
  to it (level 1 of the join below).
- The join. Three levels were laid out after QA pass 16; the first, a graded soft edge,
  is built. The two others are for later, in this order:
  1. An inpainting ControlNet: a ControlNet that is given the kept pixels and the mask,
     so the model knows what it continues. The app already imports and runs ControlNets
     and it works with any checkpoint. SD 1.5 first (`control_v11p_sd15_inpaint`); on
     SDXL there is no one reference file (to survey), and the memory is the obstacle:
     an extension to 1536 × 1024 is at 1.26 s per step without a ControlNet, with a
     5.7 s decode (section "GPU memory: sessions that give back what they took").
     What it should fix (two items moved from `backlog.md` on 2026-12-08, when the
     graded edge was kept for painted masks too rather than the edge of QA pass 16
     put back for them: that edge had the same cuts at the default width, and two
     rules would have changed the images made since; their history, with the runs
     of 2026-12-06 and QA pass 17, is in `backlog.md` at `7294fbe`, Medium):
     - a painted mask: at the default soft edge (8 px) a straight cut through hair
       or a pot rim, a mast half see-through, a smeared sleeve (QA passes 16 and 17,
       A3, B4); at 32 px a rim that fades out along the mask's edge, where pass 16
       had a whole pot (the one case the graded edge made worse); in the window a
       lighter rectangle with straight edges inside the mask (E3), and a dark smudge
       along the top with a mask and a side at once (E2);
     - an extension on SD 1.5: on the left the table ends at the join and other
       furniture starts beside it; on the right the wall changes tone along a
       straight line at the join; at the bottom a garment ends on a straight line
       (E1). The new part starts its own scene instead of continuing;
     - a plain area (QA pass 14, J10 and H7): painting over sky leaves a hazy patch
       with visible bands or a soft rectangle where the strokes were, and what the
       prompt asks for may not appear; replacing an object blends well (F4, F10);
     - the asked object not followed ("a small green rowing boat": a boat of another
       colour each time).
  2. An inpainting UNet (9 input channels: the image, the mask, the kept pixels): the
     best continuation, but a model of its own. To keep the style of a checkpoint the
     import would merge "inpainting minus base" into it, which needs two more downloads
     of several GB per family and another export. Costly for what it adds over the
     graded edge and the ControlNet.

## Recolour: what is left

Built: a painted area given a new colour with its lighting kept
(docs/10_pipeline/recolour.md).

- Following the lightness of the typed colour too. Today the lightness of the area is
  kept, so a dark colour comes out lighter than typed (`#1a2f6b` gives a periwinkle,
  QA pass 16, F1). To find: a switch, or a part of the typed lightness, without losing
  the folds and the light.

## Upscaler: what is left

Built: the Upscale button (x2 / x4), the hires mode "Upscaler" and its question,
`--headless-upscale` (docs/10_pipeline/upscaler.md).

- A field for the upscaler folder in the settings window (`config.json` only today).
- The Upscale button keeping an SD 1.5 model loaded when there is room (the hires mode
  shows it fits), instead of always releasing it. The same point is under "GPU memory:
  deciding on what is detected".
- If wanted: a choice of upscaler in the window (the description and tags are there for
  it), and a recommendation from the image's SD model.
- The hires mode has not been run on other styles than one portrait and the QA images.

## Few-step LoRAs: what is left

Built: the LCM sampler, the SGM uniform schedule, one UNet run per step at CFG 1
(docs/10_pipeline/scheduler.md, "Few-step models and LoRAs").

- To find out: Hyper-SD and DMD2 LoRAs (not tried); how a few-step LoRA behaves beside
  a style LoRA, with hires, Edit, inpainting and ControlNet.
- Undecided: the settings proposed when a few-step LoRA is ticked (today the user sets
  sampler, schedule, steps and CFG; LCM on another model gives a blur with no warning);
  DPM++ SDE, the sampler some Lightning checkpoints name.

## LoRA formats: what is left

Built: LoRA and LoCon (convolution layers) (docs/30_lora/lora_matching.md,
lora_key_format.md).

- LoHa and LoKr are not applied; the log names them.

## LoRA trigger words in the LoRA list (asked 2026-12-09, nothing designed)

On the Generate screen, each LoRA of the list says what its trigger words are (a
tooltip, or a line under its name), so that with many LoRAs one is reminded how to call
each. From `ideas.md`, "LoRA trigger words"; useful without any training.

- A LoRA trained in the app: the word is exact, `imagegen.trigger_word` in the file's
  header (`scripts/train_lora.py`).
- A LoRA from elsewhere: many files carry their training tags in the header; the most
  frequent ones can be shown, as a hint and said to be one. To check first: how many of
  the LoRAs in use have them, and under which keys.
- To decide: a click that puts the word in the prompt; the warning "a ticked LoRA's
  trigger word is not in the prompt" of `ideas.md`, "Checks before generating".

## Long prompts: what is left

Built: up to three chunks of 75 tokens, `BREAK`, the count on the card
(docs/10_pipeline/pipeline_orchestration.md). It is compatibility with long and copied
prompts, not a quality lever: chunks do not see each other, and more text means less
weight per word.

- If wanted: more than three chunks (longer texts have not been run), showing on the
  card where a chunk ends.

## A prompt per region: what is left

Built on SD 1.5 and SDXL, headless and in the `REGIONS` card, and seen on Windows in QA
pass 20 (docs/10_pipeline/regional_prompt.md). The regions say which text counts where;
the model still chooses where it draws. In the order to take them:

1. **Placing what is not a person.** With a pose the traits stay with their figure (6
   of 6 in the pass), and a pose cannot place a wolf. Run on 2026-12-08 (the doc,
   "more seeds, three regions, a depth or an edge ControlNet"): with the depth or the
   edges of an image that has the layout, an elf and a wolf are in their place at
   every seed (SD 1.5 15 of 15, SDXL 3 of 3), where the regions alone give both in 5
   of 7 and 2 of 3; and the regions keep the traits of one off the other, which the
   depth with one prompt does not (a leak in 1 of 5 on SD 1.5, 2 of 3 on SDXL). But
   the picture came from a finished image and wins over the text: its shapes, its
   poses and its trees are kept, a knight asked on the depth of a cloaked elf is a
   cloaked figure. To try next, with nothing to build: a rough picture made by hand
   (grey shapes where each subject goes) as the depth image. If it places the
   subjects and leaves the rest to the text, what to build is a way to sketch where
   things go on the card.
2. **Three regions and the weight of the prompt alone**: run on five seeds each on
   SD 1.5 the same day. Three regions: all three subjects in 0 of 5 at 768 x 512 and
   1 of 5 at 1024 x 576. A base weight of 0.2 changes nothing, 0.4 loses a subject
   more often; regions that do not touch do not place better (both subjects in 1 of
   5). Nothing to change in the weights came out of it; why a subject is missing or
   merged was not looked into, and what point 1 finds comes first. Read the same day
   (the doc, "what others found on this method"): the method is known to place
   little and to lose or fuse subjects; its authors' answer is a "bootstrapping"
   phase in the first steps, not built here. Two things to try came out of it, in
   the doc's "To see": that phase, and a subject drawn in its place by a second run
   with a mask.
3. **The card.** Not in the window: the weight of the prompt alone, parts of unequal
   size, painted regions. Not built at all: a weight per region, a negative prompt per
   region.
4. **The time.** A region is one more UNet run per step (1.5 times the plain step with
   two, 2 times with three). The other known method mixes the texts inside the UNet's
   attention in a single run; here it means a new export of every model, and whether it
   places better was not measured. Not before 1 and 2 say what is missing.
5. **A LoRA per region** (a character LoRA on each side): not possible as LoRAs are
   applied today, merged into the weights for the whole image. It belongs with the
   reusable character below.

## Experiments: a reusable character, placed in different scenes

Goal (Guillaume, 2026-12-04): build a character once, reuse it, put it in different
scenes. And the daily annoyance behind it: the prompt is one long line, so changing one
thing means finding it in the whole prompt. These are experiments: each one is tried and
looked at before anything is designed.

**1. A prompt made of blocks.** Built as an option next to the classic prompt: a
Classic / Blocks switch, six fields (Character, Outfit, Pose, Scene, Lighting, Style),
saved with presets and images (docs/85_prompt/prompt_dsl.md). Left:

- The library: save a block under a name ("Mira", "rainy café") and pick it on its
  field. The part that gives "build a character once". To propose once the fields have
  been used.
- Enhance on a prompt in blocks (not offered today): the LLM filling one block belongs
  to the enhancer rework below.
- A character card carrying its LoRA and trigger word.
- Classic → Blocks cannot sort a flat text: it all lands in Character.

**2. Consistency ladder.** Not run. One character in five scenes, compared by eye at
each level:

- text block only (expected: same hair, clothes and build, the face drifts);
- with a character LoRA (a downloaded one is enough for a first look);
- with the detailer of experiment 4 on top.

Tells how much each level buys, and whether the text block alone is ever enough.

**3. A LoRA from picked images.** Not run. The route to a character of one's own:
generate many images from the character block, pick about twenty that look like the same
person, train a LoRA on them. The character becomes a card: LoRA, trigger word,
description block. It is step 1 of "Training a LoRA" below, which holds the plan.

**4. Detailer.** Built for faces: a Detail button on a finished image and
`--headless-detail`, with the pose detector, the image's own model, prompt and LoRAs
(docs/10_pipeline/detailer.md). Left:

- A face detector of its own, with a confidence slider (decided 2026-12-06, after QA
  pass 16). Today the face comes from the face points of the pose detector: the windows
  of a farmhouse were redrawn as a face (score 0.38), a helmet in pass 14 (0.51), so no
  threshold separates them from small real faces, and one face of seven comic panels is
  missed. To do: choose a small face model that exports to ONNX (the usual one in other
  tools is a YOLO face model, with a confidence of 0.3 by default), a decoder for it in
  `src/detect/`, a "Confidence" slider beside the Detail button and a flag on
  `--headless-detail`. To find out first: the scores it gives on the faces of 20 to
  60 px of the comic panels, drawn ones included.
- Hands: headless only (`--hands`). The boxes are not dependable on drawn characters and
  the gain on a photo is small. To think over rather than tune.
- The face redrawn with the character's block and LoRA only: waits for the block library.
- A setting for the strength in the window; a "detail every image" switch on a
  generation.
- A pale face on an image made with a LoRA (QA pass 16, I3 and I1; moved from
  `backlog.md` on 2026-12-08): on an image made with a LoRA at 0.6 the redrawn face
  is paler, lower in contrast and hazier than the rest, with no seam, though the log
  says the LoRA is applied; on three people one face lost its stubble. Cause not
  looked for. To look at with the face detector above, since nothing of the detailer
  is tuned until then.

**5. Guidance variants.** Not run. At each step the model predicts with and without the
prompt, and CFG is how hard the image is pushed from the second to the first; a hard push
follows the prompt but burns contrast and colours. Variants that change only that
combination, so no export: the push applied in the middle steps only, a rescaled push
(this one exists: `--cfg-rescale`, docs/10_pipeline/cfg_guidance.md), a projected push.
To find out with the golden harness prompts: is the burnt look gone at high CFG, on
SD 1.5 and SDXL. If yes, CFG stops being a setting to worry about.

Related, not experiments of this group:

- Two characters in one scene: traits bleed from one to the other. Built: a prompt per
  region of the image (docs/10_pipeline/regional_prompt.md), which keeps them apart
  when a pose places the figures.
- A reference image instead of a LoRA (IP-Adapter family): one image, no training, but a
  re-export of every model. The expensive route here. The comic-strip wishlist ranks it
  first (last section).
- The new models may do this natively: FLUX.2 klein is said to take reference images and
  an instruction ("put this character in a café"). Not verified for the 4B version; to
  check first in the klein spike below, because it would change the weight of that spike.

## Training a LoRA (planned 2026-12-08; steps 1 to 3 done, step 4 built in part on 2026-12-09)

A LoRA trained from images chosen in the app: a character first, then an outfit or an
object, then a style. The steps are in the order they depend on each other. The memory
and time figures of step 1 were measured on 2026-12-09; the others are what is usual
for these trainers.

What does not depend on any choice:

- Training reads the original `.safetensors`, not the app's ONNX export.
  `import_source.json` records where it was.
- Training needs a CUDA PyTorch. The import's environment has a CPU one.
- The result is a Kohya-format file, plain LoRA or LoCon: what `LoraInjector` applies.
  LoHa and LoKr are not applied, so they are not trained. DoRA: not checked.
- The card is shared with Windows, and one heavy run at a time applies.

**1. The experiment.** No app code. To find out: does the training fit in 12 GB, how
long it takes, and whether a LoRA trained on generated images holds the face.

- The images: a character block written for it, many images generated in the app, about
  twenty picked by eye. The model is Animagine XL 4.0 (chosen 2026-12-08), for the
  images and for the training; the character is chosen too, outside this file. The captions
  come from the generation data of each PNG, with a trigger word added by a small script.
- The trainer: kohya `sd-scripts` as it is, in a throwaway environment on the Linux box.
  It is the reference: if the result is bad, the cause is the images or the settings.
  Read from its pages on 2026-12-08 (version 0.13.1): Python 3.10 recommended, 3.11
  and 3.12 "will work but not tested"; torch 2.6.0 or later, not in its requirements
  file, tested with 2.6.0 on CUDA 12.4; its own pins (diffusers 0.40.0, transformers
  5.17.0, accelerate 1.15.0) are not the import's. It takes a single SDXL
  `.safetensors` file and writes a `.safetensors` LoRA (`networks.lora`, `conv_dim`
  for LoCon). Its pages give no figure for the card's memory or the system's: a short
  run of a few steps reads both peaks before a full training. For low memory it names
  `--cache_latents`, `--cache_text_encoder_outputs` (with `--network_train_unet_only`),
  `--gradient_checkpointing`, `--mixed_precision bf16`, `--sdpa`, and `AdamW8bit` or
  Adafactor with `--fused_backward_pass`. Its block-swap page was not read.
- SDXL only (decided 2026-12-08): 1024, UNet only, latents and text embeddings cached,
  batch 1; expected to be tight on 12 GB, about an hour. SD 1.5 is not part of the
  experiment.
- Judged with the consistency ladder (experiment 2 of the character group above): the
  same character in five scenes at fixed seeds, with the text block only and with the
  LoRA, and the share of layers matched in the app's log.
- Not settled by it: training the text encoders, a style, a Windows install.

Run on 2026-12-09 on the Linux box (sd-scripts at `88ff6b5`, Python 3.12, torch
2.6.0 on CUDA 12.4), with 23 generated images of one character, captions without the
look and outfit tags and a trigger word. Rank 16, alpha 8, UNet only, AdamW8bit,
learning rate 1e-4 constant, bf16, gradient checkpointing, the latents and text
embeddings cached, batch 1; 10 repeats and 10 epochs, 2,300 steps.

- It fits: 7.3 GB at the peak on the card, at 1024.
- It takes 36 min 43 s (1.04 steps per second), 38 minutes with the loading.
- The system memory is the limit, not the card: sd-scripts holds the whole checkpoint
  in float32 on the CPU while loading, and the available memory fell from 18.7 GiB to
  3.3. A first try with an IDE open was stopped by the guard before the first step.
- The app applies the file as it is: 722 of 722 UNet layers, no miss.
- The character holds. With the trigger word alone, in three scenes that are not in
  the images (a street, a road, a close-up; five images in all for an epoch), epochs 4 to 10 give
  the hair, the eyes, the tunic, the cape, the bandages, the boots and the sword. What
  drifts: the cut of the pants, the eye colour in close-up, the hair a shade darker.
  Epoch 10 is darker than epoch 8 and moved the sword once; epoch 8 was kept.
- Not done: the ladder as written (three scenes and not five, and never the text block
  alone beside the LoRA); a rank or a learning rate other than these.

**2. A CUDA Python environment, by a switch** (decided 2026-12-08). One environment
with two states. The light one is today's and stays the default. The CUDA one is the
same environment with the CUDA build of the same torch version, `onnxruntime-gpu` in
place of `onnxruntime`, and what training needs: a second requirements file installed
on top of the first, through `PythonEnvManager` (its signature then covers both files).

- In the window: the Train dialog says training needs it, with the size of the download
  (about 2.5 GB), and offers to install it; Settings shows the state, with the same
  button and one to go back to the light state. Offered on an NVIDIA card only.
- The import uses whichever state is there. In the CUDA state `verify_model.py` runs
  its fp16 UNet check, which is skipped today, so an import is checked in full.
- To find out first: which CUDA builds exist for the pinned torch and how pip swaps one
  build of a version for the other; whether `onnxruntime-gpu` finds its CUDA libraries
  inside the environment on Windows; whether the exports are the same files in the CUDA
  state (one SD 1.5 and one SDXL import on Windows, hashes compared with today's). If
  they are not, the import keeps a light environment of its own and there are two.
- Read on 2026-12-09: torch 2.15.0, the pinned version, is the latest. Its CUDA builds
  are on two indexes of download.pytorch.org only, `cu132` and `cu134` (CUDA 13.2 and
  13.4), both with Windows files for Python 3.11 and 3.12; there is none for CUDA 12.
  The `cu132` Windows file for Python 3.12 is 2.1 GB.
- Read on 2026-12-09 from release notes, pull requests and guides, nothing run:
  - The build is `cu132`. The CUDA 13 files need driver 580 or newer and the card's is
    610.88; `cu132` is the stable one (driver branch 595), `cu134` is marked
    experimental and goes with branch 615, which 610.88 is below. So torch 2.15.0 has
    a CUDA build that suits the card and no pin change is forced.
  - pip does not swap the build by itself: `2.15.0+cpu` satisfies `torch==2.15.0`, so
    an install from the `cu132` index on top does nothing. The switch uninstalls torch,
    then installs it from `https://download.pytorch.org/whl/cu132`; the same in reverse
    to go back. Today `PythonEnvManager` runs one `pip install -r` with no index and
    its signature covers one file.
  - `onnxruntime-gpu` 1.32.0 is a CUDA 13 build, like the pin. On Windows it does not
    find the CUDA and cuDNN libraries by itself: it does once the CUDA torch is
    imported, or through `onnxruntime.preload_dlls()`, which uses torch's copies when
    torch is already loaded; called before torch is imported, it is reported to break
    that import on Windows. `ort_probe.py` has the call behind its `preload` flag, and
    `verify_model.py` asks for the providers without it and without torch imported: to
    change here. `onnxruntime` and `onnxruntime-gpu` do not sit side by side: the
    switch uninstalls one before it installs the other.
- The swap done by hand on Windows on 2026-12-09, in an environment of its own built
  from the pins file (Python 3.12, driver 610.88), not through the app:
  - The light state installs in 1 min 18 s. torch uninstalled and installed from the
    `cu132` index: 1 min 6 s with its 2,108 MB download. `onnxruntime` uninstalled and
    `onnxruntime-gpu` 1.32.0 installed: 7 s, 158 MB. No other package moves and
    `pip check` finds nothing broken. The environment is 3.7 GB on disk.
  - torch `2.15.0+cu132` sees the card and runs on it; the cuDNN inside it is 9.26.
  - `onnxruntime-gpu` runs an SD 1.5 text encoder on the card with the libraries of the
    torch file alone, so that cuDNN suits it: with torch imported first, or with
    `preload_dlls()` and torch not imported, and in both cases also with `PATH` cut to
    Windows' own folders. With neither and the cut `PATH` the session falls back to the
    processor (`cublasLt64_13.dll ... is missing`); with the test computer's own `PATH`
    it passes on the CUDA 13.5 installed there, which says nothing for another
    computer. So `verify_model.py` asks for the providers with the `preload` flag.
  - An SD 1.5 import in that CUDA state (`perfectdeliberate_v5SD15`, `import_model.py`
    by hand, 84 s) gives the files of the import made in the light state on
    2026-12-08: the four graphs, their four weight files and the two LoRA base-weights
    files are the same files. The verification runs in full, on the card: the fp16 UNet
    check, skipped in the light state, passes, so `model.json` says `"unet": "ok"` and
    `"verified": true` where the light state writes `"skipped"` and `false`; nothing
    else differs in it. What the app does with `verified` was not read.
  - An SDXL import in the same state (`juggernautXL_ragnarokBy`, 197 s where the light
    state took 227) gives the files of the light state's too: the five graphs, their
    five weight files and the three LoRA base-weights files. `model.json` differs by
    the verification alone: the UNet and the VAE decoder, both skipped in the light
    state, are checked and pass. Free memory on Windows fell to 459 MB for one sample
    while the checkpoint loaded (31 GB computer).
  - The checks do run on the card: opened the way `verify_model.py` opens them, the
    SDXL UNet's session gets the CUDA provider and the card goes from 279 to 5,570 MiB
    (3.7 s to open, 1.1 s for the run). The script itself does not show it: it writes
    "GPU" because the provider is in the package and never reads which provider the
    session got, so a quiet fallback to the processor would print the same lines. To
    change here, with the `preload` flag.
  - So what was to find out first is found: one environment with two states holds, and
    the import needs no light environment of its own. `model.json`'s `verified` is
    read nowhere in the app, but `verification.unet` beside it is: when every image
    of a run is NaN and the UNet was not checked, the error says the export itself may
    be broken. So the CUDA state has a use before any training: an import is checked
    in full.
  - The way back works the same way: `onnxruntime-gpu` uninstalled and
    `onnxruntime==1.32.0` installed, torch uninstalled and `torch==2.15.0` installed
    from PyPI, 39 s with the files pip had kept (about 145 MB to download otherwise).
    torch is `2.15.0+cpu` again, a session runs on the processor, `pip check` finds
    nothing broken, the package list is the first one's and no CUDA library of ONNX
    Runtime is left behind. The environment is 1.1 GB in the light state, 3.7 GB in
    the CUDA one. Tried in one order only (ONNX Runtime, then torch).
  - Not done: the swap through `PythonEnvManager`. The trial's environment and its two
    exports were deleted afterwards.
- The design in the app, proposed and approved on 2026-12-09. Its first part is
  built (the rules, the scripts, the flag; docs/55_import/import_pipeline.md, "The
  two states"), with tests. Two things differ from the lines below: the sentinel is
  removed before a swap starts (an interrupted one then leaves no finished-looking
  environment), and going back uninstalls torch and both ONNX Runtime packages
  before the plain install. The Settings button comes after a first trial of
  step 3 (decided 2026-12-09), since step 3 may change what the CUDA state holds.
- Part 1 tried on Windows on 2026-12-09, on the import environment the app uses:
  - `--headless-python-env cuda` brings it to the CUDA state in 48 s, with the
    torch file still in pip's cache: the three commands of the swap and no other.
  - An SD 1.5 import (`perfectdeliberate_v5SD15`, 104 s) and an SDXL one
    (`juggernautXL_ragnarokBy`, 191 s), `import_model.py` run by hand with that
    environment's Python: every graph, weight file and LoRA base-weights file is
    the same file as the app's copy of 2026-12-08. `model.json` differs by the
    verification alone: every check `ok`, `verified` true. The UNet's line names
    the provider its session got, `CUDAExecutionProvider`; 5.5 GB on the card at
    the peak for SDXL.
  - The SDXL import was stopped twice by the trial's memory guard while the
    checkpoint loaded: Windows had 11 GB free at the start, 6 GB being held by
    WSL after a build. With 22 GB free it passed, 2.4 GB free at the lowest. The
    load takes about 19 GB for a few seconds, in either state.
  - The environment was left in the CUDA state.
  - Not done: an import from the window in the CUDA state; the way back to the
    light state through the app; a computer with no CUDA of its own on `PATH`.
- Part 2, the Settings button, written on 2026-12-09 after the first trial of step 3
  (which needed no new package, so the sizes stand): a row "Python packages" in the
  Settings window, its change on a thread of its own with pip's last line and Cancel,
  the install confirmed by a second click that shows the sizes, and one user of the
  environment at a time (a change refused during an import, an import waiting for a
  change). Tested headless with stand-in Pythons, then in the window on Windows on
  2026-12-09. QA pass 28 stopped at its first change: pip could reach nothing (a
  certificate file named by the pass was gone) and the change uninstalled torch before
  it failed. Since then a change first runs its installs as dry runs and removes
  nothing when one fails. QA pass 29 (exe `efabde3`) passed all it ran: the row in its
  five states, the changes in both directions (about 48 s to light, 58 to 83 s to
  CUDA), a Cancel and a closed app repaired by the next click, an import waiting for
  a change, the UNet checked on the card in the CUDA state. Not done: the row's text
  when an install fails after its check passed was not seen; the folders pip left in
  `site-packages` (3.5 GB after that pass) are deleted by a setup since, which was
  not built for Windows (`qa.md`, "Written after QA passes 28 and 29").
- The design as it was proposed:
  - `PythonEnvManager`. The state that is wanted is a small file in the environment's
    folder (`.state`: `light` or `cuda`, absent means light), written before a swap
    starts, so that a swap that was interrupted is finished by the next setup. The
    sentinel keeps its first line, the signature of the pins file, and gains a second
    one, the state that was installed; no second line means light, so the environments
    of today stay ready. Ready: the signature matches, the installed state is the
    wanted one, the packages are visible. The versions of torch and ONNX Runtime are
    read from `requirements_import.txt`; the index name, `cu132`, is a constant to
    change with the torch pin. To the CUDA state and back: the commands of the trial.
    When the pins file changes in the CUDA state, a plain install would put
    `onnxruntime` beside `onnxruntime-gpu`: a setup in that state is the plain install,
    then the swap again. The list of pip commands of each case is a headless function,
    tested in `domain_tests`.
  - `verify_model.py`. `import_model.py` starts it in a Python of its own, where torch
    is not loaded: on the test computer it found the CUDA 13.5 installed there through
    `PATH`, and on a computer without one it would fall back. It asks for its providers
    with the `preload` flag (only when a GPU provider is in the package: what
    `preload_dlls()` does in the light state was not tried), reads the provider each
    session got, and reports the check as skipped, with the reason, when the card was
    asked for and the processor answered.
  - The switch. In Settings, beside the line that shows the card: the state, and one
    button with the sizes (2.1 GB to download, 2.6 GB more on disk), or the one to go
    back; pip's last line and Cancel while it runs. On Windows with an NVIDIA card
    only; Linux was not tried. Refused while an import runs, and an import waits for a
    swap. The Train dialog offers the same button once it exists.
  - In two parts: first the rules, the scripts and a command-line flag that switches
    (`--headless-python-env cuda` or `light`), tried on Windows without the window,
    the import comparison run again through the app's own code; then the Settings
    button, which needs a QA pass in the window.

**3. The app's trainer.** `scripts/train_lora.py`: a loop of our own on the pinned
`diffusers`, with the `PROGRESS:` protocol of the import, compared with the result of
step 1 on the same images. Our own loop and not `sd-scripts`, because that one brings
its own pins, which the import's cannot follow, and a second environment with them.
New packages only (perhaps `peft`); no pin changes. From step 1: the checkpoint is
loaded in half precision or straight to the card, since the float32 copy on the CPU is
what nearly filled 19 GiB; and the settings of step 1 are the ones to start from.

Written on 2026-12-09 (docs/30_lora/lora_training.md), with tests of its rules. SDXL
only, the 722 layers and the LDM names of step 1's file, no new package (`peft` is not
needed: the LoRA layers are a few lines; torch's AdamW in place of the 8-bit one, which
would bring `bitsandbytes`), so the CUDA state of step 2 holds what it needs as it is.

Run on Windows the same day, in the CUDA state of the import's environment, on step 1's
23 images and with its settings:

- 10 steps first, then the 2,300: 32 min 32 s (0.85 s per step, where `sd-scripts` took
  0.96 on the Linux box), 33 minutes with the loading. A file at each epoch, 85.4 MB,
  with the 2,166 tensor names, shapes and precision of step 1's file.
- The card: 7.8 GB at the peak for the whole card, 6.3 GB of it torch's own tensors.
- The mean loss of an epoch stays between 0.087 and 0.11, step 1's range.
- The app applies the file: 722 of 722 UNet layers, no miss.
- The character holds as in step 1. Epoch 8 against step 1's epoch 8, on the five
  prompts and seeds of step 1's comparisons, made by the same build: the same pose and
  framing on each seed, the hair, the eyes, the tunic, the cape, the bandages, the
  belt, the gloves, the boots and the sword. Ours is a shade darker in the hair on two
  of the five. The weak points are step 1's: the cut of the pants, the eye colour in
  close-up.
- The load took about 18 GB of system memory for a few seconds in both runs (0.5 to
  0.7 GB left free of 19): the import's loader builds the UNet and the VAE with real
  float32 weights before the checkpoint's go in. Changed the same day for the training
  only (`low_cpu_mem_usage`, the exports as before): about 7 GB and 7 s to load, on
  runs of 10 steps, with the same loss and the same card peak. The 2,300 steps were not
  run again with it.
- Two runs with the same seed do not give the same file. The starting weights of the
  LoRA were not seeded in the first runs; they are now, and two runs of 10 steps still
  end 0.4 % apart in the down matrices: the card's arithmetic is not repeatable to the
  bit. Not looked for: which operation, and what a repeatable mode would cost.
- Not done: another dataset, another rank or learning rate, a computer with less
  memory.

**4. The Train screen** (designed with Guillaume on 2026-12-09; the headless part and
the three parts of the screen built that day, see "In this order"). A
screen of its own, reached from the menu beside Generate and Import Model: training
does not belong on the Generate screen, and the marks of the contact sheet are not
used for it.

- **A dataset is a folder made for it, and it stays.** Images, and beside each a `.txt`
  with its caption: the format `scripts/train_lora.py` reads, and that of other
  training tools. A dataset is any folder, chosen with the folder chooser (decided
  2026-12-09; before, a `datasets\<name>\` library folder): opening and creating are
  the same chooser, the datasets opened last are listed and kept in `config.json`,
  the last one comes back with the screen, and opening writes nothing into the folder.
  It is never the output folder itself. A folder with hundreds of images is not asked
  about: the thumbnails are only read for the rows in view. What is in the folder is
  what trains, and it can be trained again with other settings.
- **Adding images** copies them into the dataset: from the output folder through a
  grid to tick, or from anywhere through the file chooser. A caption can be given at
  the same moment.
- **The caption is a file the user has seen**, never a rule applied when the training
  starts, and never the image's prompt taken silently: a prompt says what was asked,
  not what came out, and carries quality tags, weights and `BREAK`. The caption editor
  (an image shown large, its caption beside, the token count under the field as under
  the prompt) offers "Start from the image's prompt", which fills the field with the
  recorded prompt for the user to correct; step 1 trained on such captions with the
  look and outfit tags taken out. Without the editor a caption could only come from
  outside, so the editor is part of the first version of the screen.
- **The grid** shows the dataset. An image without a caption is greyed and cannot be
  selected, and the screen says how many are in that case: never silently. An image is
  taken out of a training by a tick, remembered in a small file of the folder; the
  screen deletes no image file.
- **Before a training, what cannot be passed**: a model that is not SDXL, a checkpoint
  file that is no longer where `import_source.json` says, the light state of the Python
  packages (with the install button of Settings), no usable image.
- **Before a training, what is only said** (the user may start all the same):
  - images without a caption, left out;
  - too few or too many images for the preset (15 to 30 for a character, an outfit or
    an object, 50 to 200 for a style: the figures of training guides; ours is one run
    of 23), with "the result may not be good";
  - a caption longer than the 75 tokens the trainer's text encoders read (the exact
    count of the app's tokenizer, no model run; to check first: that
    `pipe.encode_prompt` does cut there);
  - every caption the same; the trigger word missing for a character;
  - a small image (the trainer never enlarges); the same file twice;
  - the card or the system memory short (measured: 7.8 GB on the card, about 7 GB of
    system memory while the checkpoint loads); the disk (ten epochs are about 850 MB);
  - a LoRA of that name already there.
  The number of steps and an estimate of the time are always shown (23 images: 2,300
  steps, 33 minutes on the 12 GB card).
- **The settings**: a name, a trigger word, the model, a preset (a character, an
  outfit or object, a style without a trigger word) and a length. Rank and learning
  rate are the preset's; not shown in the first version.
- **The length** (decided 2026-12-09): a number of steps that the user sets, 2,300 by
  default, the one length that was run. It is derived from nothing: before, it was
  images x 10 repeats x 10 epochs, two numbers of the preset nobody saw, so adding
  images made the run longer (10,000 steps and over two hours for 100 images). The run
  goes through the images in shuffled passes until it has made that many steps, and
  writes ten files evenly spaced for the sheet of the epochs. Beside the length the
  screen shows what follows from it: "each image is seen about N times" (steps /
  images) and about how long. Written 2026-12-09 in the script (`--steps`), the checks
  and the runner, and `--headless-train --length N`; "repeats" is no longer a thing of
  the app, and the command line's `--max-steps` of the same day is gone (a trial of a
  minute is `--length 10`). A first idea, working a whole number of repeats out of a
  target, was dropped: it rounds (40 images and 2,300 give 2,400) and cannot go under
  one repeat. Not known: which length suits how many images (training guides disagree
  on holding the steps or the times each image is seen), and from how few or how many
  times seen a warning should be said; no such warning is written.
- **The run**: a headless `LoraTrainer` built like `ModelImporter`. It takes the Python
  environment's lock (an import or a change of the packages waits), gives back the
  app's loaded models (`sd::withLoadedModelsReleased()`) and the LLM, starts the script
  and reads its `PROGRESS:` lines: the phase, step / total, Cancel. The screen cannot be
  left while it runs, as the menu during an import.
- **The result**: `<LoRA folder>\<name>.safetensors` with its trigger word in the
  header, in the LoRA list by itself; the file of each epoch in a subfolder, which the
  list does not scan.
- **The sheet of the epochs**: one image per epoch on the same prompt and seed, side
  by side (step 1 kept epoch 8 over epoch 10, chosen by eye). The user's choice: a box
  to tick before the training, and a button afterwards when it was not ticked. The
  screen proposes the prompt (the trigger word and a plain scene) and the seed. A click
  on an epoch's image makes that epoch the main file.
- **"Try it"**: opens Generate with the new LoRA ticked and the trigger word in the
  prompt. It uses the epoch chosen on the sheet; without a sheet the last one, and says
  so.

In this order:

1. Headless: the dataset's rules and checks with their domain tests, the runner,
   `--headless-train` on a folder, tried on Windows without the window.
2. The screen, in three parts. A QA pass in the window at the end.
   1. The menu button, the screen with its way back, "Open a folder" and the datasets
      opened last, the grid read-only (thumbnails, names, the images without a caption
      greyed, the counts). Built 2026-12-09 (docs/70_ui/ui_architecture.md, "Train
      screen"); passed QA pass 30 on Windows.
   2. Adding from the output folder through a grid to tick, the caption editor, ticking
      an image out. Built 2026-12-09, passed QA pass 30 on Windows.
      After an add the caption of the first image copied opens, and "Next without" goes
      from one image without a caption to the next. The token count under the field
      does not include the trigger word (it is a setting of the third part).
   3. The settings with the length, the checks, the run and its stop. Built
      2026-12-09, passed QA pass 30 on Windows with real trainings from the window
      (2,300 steps in 34 min 15 s, a stop, the window closed). The model's original file
      can be named on the page when the import left no record of it, and is kept per
      model in `config.json`. The settings typed are kept until the app is closed, not
      saved.
3. Adding files from outside; the sheet of the epochs and "Try it".
   - The sheet, first part: built 2026-12-09 (docs/30_lora/lora_training.md, "The sheet
     of the epochs"): the tick before a training, the page with its prompt and seed, the
     images made one after the other with the Generate screen's settings for the model,
     the grid. Passed QA pass 31 on Windows with a real run (ten images in 5 min 45 s).
   - Second part, built the same day: a file of the sheet kept as the LoRA of the list
     (the app's loaded models given back first), "Try it", the trigger word read from
     the file's header. Passed QA pass 31: the kept file is the one the next image
     uses.
   - Files from outside, first part, built the same day: "Add files..." (the file
     chooser with several files, a `.txt` of the same name as its image's caption).
     Passed QA pass 31 on Windows.
   - Second part, built the same day: files dropped on the dataset page (Windows only,
     an OLE drop target on the window: SFML has no file drop up to 3.1.0). Compiled for
     Windows; passed QA pass 31 (the drops made by hand).
   - Written after pass 31, 2026-12-09: an empty seed is one drawn for the whole
     sheet; what the page says while a file loads and once Stop is clicked; a sheet
     made again takes the place of the one before only when all its images are made; a
     training removes the sheet of its name at its start. Passed QA pass 32 on Windows
     (18 of 18).
   - Written after pass 32, 2026-12-09, not seen on Windows (`qa.md`, "Written after
     QA pass 32"): the Stop button no longer moves during a sheet; the page of another
     LoRA opens on its own prompt and seed; the check line says the sheet goes.

Later, not designed: a tagger model that writes the captions from the images (the
usual way of training tools; a model to ship and a list to correct); SD 1.5; carrying
on a run that was interrupted.

**5. Later: a slider LoRA.** Trained from a pair of prompts ("flat light" / "dramatic
light") and no images, used as a slider in the window. Another training method, which
`sd-scripts` does not do; an experiment of its own once the chain works.

The pinned Python packages were brought up on 2026-12-08, apart from this plan (torch
2.15.0, diffusers 0.43.0, transformers 5.27.0; docs/55_import/import_pipeline.md).
Training asks for no further pin change: each changed pin means validating the exports
again. One would be forced only if torch 2.15.0 has no CUDA build that suits the card,
which is the first thing step 2 has to find out.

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

## A built-in agent (to try; discussed 2026-12-05, nothing designed, nothing built)

Asked by Guillaume on 2026-12-05: talk to the app instead of setting it up. His scenario:
"give me a picture of a cat", then "anime style", then "the cat chasing a mouse". And
what he saw a Claude agent do with the headless CLI for the comic strips: generate a
few images, choose the best, fix what is wrong. Wanted both ways: connected to Claude or
another existing service, and ideally fully local. Decided: it will be tried, not now;
the blockers come first. Everything below is from the discussion, nothing was run.

An agent is three parts. The first two are the same whatever model decides.

- **Tools**: the app's actions as a list a model can call (prompt and settings, model
  and LoRA, generate, generate from an image, inpaint with a mask, ControlNet, upscale,
  read an image's generation data). The headless flags already cover most of them.
- **A chat panel** in the window: the conversation, thumbnails of the results, a way to
  accept or refuse an action.
- **A brain**: the model that chooses the tool. Behind one interface, as
  `IPromptEnhancer` is today, so that it can be an online service, a server on the same
  machine or a model loaded by the app.

Blockers, in the order they would be done:

1. **The tool layer.** One description of each action and one way to run it inside the
   app, through the same queue as the buttons (one job at a time, cancel always works),
   with limits (a number of generations per request, no deletion). Useful before any
   agent exists: given to an outside agent (an MCP server, about 1 to 2 days on top), it
   tells whether an agent driving the app is worth the rest.
2. **A test set**: about 200 requests with the calls expected for each. Without it no
   model can be chosen and no training can be judged.
3. **What a follow-up changes.** "Anime style" keeps everything and changes the style:
   an edit of one block of the prompt in blocks (Character, Outfit, Pose, Scene,
   Lighting, Style). To settle: whether the agent always works on blocks, and what it
   does with a classic prompt (Classic → Blocks cannot sort a flat text today).
4. **The chat panel.**
5. **The online brain.** No HTTP library is linked today (SFML, OpenCV, nlohmann json,
   ONNX Runtime only): one with TLS is needed on Linux and Windows. No official Claude
   SDK for C++: plain HTTP with JSON. Two request formats (Claude's and the OpenAI-style
   one) cover most services and the local servers (Ollama, llama.cpp), which makes "a
   server on the same machine" the cheap local route. To decide: where the key is kept,
   an opt-in that says prompts and images leave the machine, small versions of the
   images to limit the cost.
6. **The local brain.** The current 3B model failed 4 Enhances of 25 on one JSON answer
   (QA pass 12), and an agent needs many right calls in a row. In order: answers forced
   to valid JSON at the token level (also wanted by the enhancer rework above), a recent
   small model that knows tool calls, measured on the test set; then, if it is close, a
   LoRA trained on a few thousand examples of "request → calls of this app", written by
   a large model and checked by running them. Training on the dev box only (Python is
   still not needed to run the app). Not verified: bringing the trained model to the
   format the app loads (ONNX Runtime GenAI), and the terms of the service whose answers
   would be the examples. The model leaves the card for each generation, as the
   enhancer does.
7. **Eyes for the local brain.** A text model cannot look at a result, and looking is
   what made the Claude agent good. Locally: small models that each answer one question,
   given to the brain as words. A tagger (what is in the image: "no mouse"), an
   image-text scorer (which of four matches the request), the pose detector already
   installed (faces and hands, for the repair), a scorer of the user's taste (below).
   Each is useful without an agent. It catches what an eye was made to see and nothing
   else; a small model that sees was judged not worth starting with on a 12 GB card.

Not blockers of the agent, but they decide how good the scenario feels, and no agent
fixes them: "the same cat" in a new action is the reusable character (a reference image
or a character LoRA, above), "a cat and a mouse" is the prompt per region (built,
docs/10_pipeline/regional_prompt.md). An instruction model (the FLUX.2 klein spike below) would do "make it anime"
directly and make the agent thinner.

**The user's preferences.** Asked at the same time: can it learn what the user likes.
It does not come by itself. Three levels, from cheap to heavy:

- Notes the agent keeps and reads at each conversation ("prefers anime, portrait
  framing, soft light"), editable by the user. No training.
- The settings and the words of the images kept, per model (`ideas.md`, "Mining the
  gallery"), and the scorer of the user's taste (`ideas.md`) to rank a batch.
- A style LoRA for the image model trained on the images kept (the training of
  experiment 3 above).

Training the language model per user is not planned: too little data per user for the
weight of it. What all three need and the app does not record: which images were
deleted. A kept image carries its generation data, a deleted one leaves nothing. A
small history file written at each generation and each deletion would be the first
step, and the earlier it starts the more there is to learn from.

## GPU memory: sessions that give back what they took (decided 2026-12-06)

The cause behind the GPU memory items of `backlog.md` (High and Medium, closed or trimmed after QA pass 18): the CUDA
sessions are made with ONNX Runtime's default options (`SdLoader.cpp`), so each keeps a
pool of the card's memory that only grows. A larger size (a hires pass, a decode at
1536 px) enlarges the pool and nothing comes back until the session is destroyed; on
12 GB one large run leaves what follows slow until the app is closed. Decided: the app
manages this itself, as ComfyUI, A1111 (`--medvram`) and diffusers
(`enable_model_cpu_offload`) do, each in its way; no patch in the meantime (taking
memory as asked for on SD 1.5 only would fix two sizes of one family and be removed
afterwards). ONNX Runtime has no call that empties a session's pool: what exists is the
two options tried on 2026-12-05 and not kept (`backlog.md`), a limit per session, and
destroying the session, which the app already does for the text encoders, the ControlNet
and before an upscale.

Built on 2026-12-07 (docs/00_overview/gpu_memory.md; the figures in `backlog.md` at
`218c65f`, High item): the harness mode that makes several runs in one process (`--headless-sequence`,
`scripts/golden/sequence.sh`; step 1), one CUDA pool shared by all the sessions of a
model (step 5), and that pool giving its free memory back to the driver after the last
decode of each image and after the encode that starts a hires second pass. Tried and
not kept, in `backlog.md` at `218c65f`, High item: the VAE built again for each decode
(step 2), the UNet and the ControlNet giving back their own pools after each pass (step 4), the weights
outside the pool (step 6, `session.use_device_allocator_for_initializers`). Measured and
not kept (docs/00_overview/gpu_memory.md, last section): the weights out of the graph's
inputs (step 8), cuDNN's search and scratch settings (steps 9 and 10); the first SD 1.5
hires pass at 768 × 1152 spills whatever they are. Seen on Windows in QA pass 18
(2026-12-07): decodes at 1024 px under 1 s for a whole session, the SDXL hires pass at
0.62 s per step (4.4 in pass 16), no run slower late than early. Left: the steps below,
each measured over several sessions (one session proves nothing):

3. A decode in tiles above a size (section "SDXL hires without the 12 GB ceiling"
   below; the upscaler already has tiling rules). It changes pixels near the joins, so
   only for the sizes that are slow today: the SDXL decode at 1536 px (2.4 s).
   What waits for it (two items moved from `backlog.md` on 2026-12-08; their history
   is in `backlog.md` at `ac4bba4`, Medium):
   - an SDXL extension to 1536 × 1024 (1024 × 1024 and 512 px on a side): 1.26 s per
     step with the shared pool (about 10 before), the decode 5.7 s (Linux CUDA,
     2026-12-07);
   - SDXL at a typed 1536 × 1024: 0.66 s per step and a 2.4 s decode on Linux with the
     give-back; on Windows in a fresh app 1.74 s per step at 100 W and a 6.9 s decode
     (QA pass 18, E2; 0.68 in pass 16): the run itself spills, as the first large
     hires pass of a process does on SD 1.5 (the cap on the shared pool, below), so the
     tiles answer the decode only. SD 1.5 at 1024 × 1024 and 1024 × 576 are no
     longer slow (0.58 to 0.63 s per step, decodes under 1 s).

Then, settings of ONNX Runtime to try (listed 2026-12-07 from its documentation and
the 1.24.4 headers; decided: in this order, each measured alone against the figures
of the shared pool with `--headless-sequence`, the ones that can change pixels
checked against the goldens). Today the CUDA sessions run with ONNX Runtime's
defaults, the shared pool and its give-back; the upscaler alone uses the `Heuristic`
cuDNN search.

7. The CPU threads of the CUDA sessions not spinning (`session.intra_op.allow_spinning`
   = 0, or fewer than the 16 threads): they wait busy while the card works. Expected:
   the same speed, less CPU load and heat, the window and other programs less slowed.
11. The ControlNet's corrections kept on the card: today each step copies them to the
    CPU and back to the card for the UNet (on SDXL about ten tensors, tens of MB, twice
    a step). ONNX Runtime's I/O binding keeps them there. A few % on ControlNet runs.
12. NHWC convolutions (`prefer_nhwc`): better use of the tensor cores in fp16; ONNX
    Runtime has to be built with them, not confirmed for the 1.24.4 package (a probe).
    Changes pixels.

A choice, not a setting: a cap on the shared pool (`max_mem`, e.g. the card less 1 GB),
so that a run too large stops with "out of memory" instead of spilling and crawling, and
leaves room to Windows. Not built: decided 2026-12-08, the app recommends the driver's
"Prefer No Sysmem Fallback" for the exe instead (docs/00_overview/gpu_memory.md, the
feature guide), which QA pass 19 measured; the cap is to try only if that proves not
enough. What it would be for (the two hires items moved from `backlog.md` that day;
their history and every figure are in `backlog.md` at `92a54cf`, Medium): with the
driver's default the first large pass of a process spills though it fits: SD 1.5
hires 1.5 from 512 × 768 (768 × 1152) at 6.2 to 7.4 s per step on Linux and 7.1 to 10
on Windows, every later one at 0.43 to 0.47; with canny, 768 × 512 with hires 1.5 at
11.3 s per step on Linux, and hires 1.2 in Latent mode at 1.67 on Windows; SDXL typed
at 1536 × 1024 at 1.74 on Windows. The line under the hires slider still warns of it. Not recommended (2026-12-07): CUDA graphs (fixed sizes, refused
with a shared pool), the TensorRT engine (an engine built per size, minutes and disk: a
project of its own), the two halves of guidance in one UNet run (the exports have a
batch of 1: a re-import).

Waiting on this (decided 2026-12-06): a warning on the SIZE card for the sizes slow on
12 GB (section below, point 3) is not built before these steps; to see again after
them. The line under the hires slider that warns of a slow second pass on SD 1.5 is
to loosen or remove after these steps (docs/10_pipeline/image_size.md).

## GPU memory: deciding on what is detected

The app reads the memory of the graphics card (NVIDIA only) and shows it
(docs/00_overview/gpu_memory.md). What it is for:

Already used for the question before a hires run in "Upscaler" mode and for the warning
under the hires slider on SD 1.5. Left:

1. The estimates behind the "Upscaler" question are rough (SD 1.5 5.5 GB, SDXL 11.5 GB,
   whatever the image size); to refine if the question comes up when it should not, or
   does not when it should.
2. The Upscale button: keep the SD model loaded when there is room, instead of always
   releasing it.
3. The SDXL hires scale: a limit or a warning from the memory detected, in place of the
   fixed clamp (section below). A warning on the SIZE card for the large sizes waits
   for the sessions that give memory back (section above).

Known limits: the figures are those of the whole card, not of the app; a check made
before a run is right in the clear cases and approximate near the edge, because the SD
model is loaded or grows afterwards. Cards that are not NVIDIA are not read.

## SDXL hires without the 12 GB ceiling (tiled VAE, VRAM-aware limits)

SDXL hires at 1.5× (1536 px) runs out of memory on a 12 GB card in the VAE: the
mid-block self-attention of the decoder (O(N²), about 2.7 GB at 1536 px), and in Pixel
mode already in the encoder (QA pass 12, H6: `/encoder/mid_block/attentions.0/Softmax`,
before any second-pass step). The app survives it with the expected message. Since the
shared pool and its give-back (section above) the rest of the card is no longer held by
the other sessions, so what is left is the size of that one buffer. Left:

- A decode and an encode in tiles (the dispatch point is marked in `SdVae.cpp`), so a
  large image never asks for one attention buffer: removes the ceiling. Step 3 above.
- Until then: the hires warning already says "slow, may run out of memory" from 1.2 on
  SDXL; a limit or a warning from the memory detected is point 3 of the section above.

## DirectML build: cards that are not NVIDIA (before a release)

The DirectML build is not supported for now (decided 2026-12-06). Only the CUDA build
is tested: no QA pass has run a DirectML build, and it is left out of the passes.
`scripts/build-windows.sh` without `--cuda` still makes one, and its code is still
edited with the rest, compiled and never run: the processor fallback of the UNet now
takes the same input list as the run on the card, and the ControlNet's session uses
the UNet's options. Before the app is given to anyone without an NVIDIA card, make
that build and run on it: an SD 1.5 generation; one with `--controlnet <folder>
--control-image <edges.png>`; a run where the UNet fails on the card, to see the
fallback to the processor (docs/10_pipeline/gpu_fallback.md); the window. Known
limits: the VAE decoder and the SDXL UNet run on the processor.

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
  1.30; the Linux builds are on 1.32.0 since 2026-12-08, the Windows build still on
  1.24.4). Also: does the 4B version take reference images
  (a character put in a new scene, see the experiments above), and do the exports keep
  that input.
- If the spike passes: txt2img-only integration, rough estimate 2–3 weeks.
- No prompt refusals when run locally (filters live in BFL's reference repo, not the weights),
  but NSFW-filtered training data means some content renders weakly.
- Design the spike so a second transformer model is cheap: Anima (below) needs the same
  skeleton (transformer instead of UNet, flow-matching sampler, a large text encoder loaded
  then released).

## New model candidates (surveyed 2026-12-03, from web sources, nothing run)

The ~12 GB card and the SD-shaped pipeline (CLIP + UNet + VAE) decide almost everything.

- **Illustrious XL** (SDXL fine-tune, anime / illustration): the cheapest to try. v0.1 to v2.0 should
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

## Captions written by an LLM, in a chosen style and fitting the image (experiments)

Goal (Guillaume, 2026-12-04): the text of a caption is proposed by an LLM, in a
particular kind of caption that it has been trained for, and knowing the image so that
the text fits it. The drawing of the text is the section above; this is about the words.
Nothing has been run. Guillaume can supply example captions.

Why it suits an LLM better than Enhance: the answer is a short free line, not JSON to
parse, and a poor answer costs nothing (several are proposed, one is picked, or asked
again). Placing and styling the text is not the LLM's job.

Telling the LLM what is in the image:

- From the prompt: known for images made in the app, and kept in the file (its
  generation data). No new model. It does not see what came out.
- From the image: a vision model describes it, any image. Small ones exist as ONNX; which
  one fits ORT GenAI and the 12 GB card is to check.

Getting the style, cheapest first:

1. Examples in the prompt: ten or twenty captions of the wanted kind given to the current
   model, more asked for. No training.
2. A LoRA on the text LLM, trained on a few hundred examples (Python, like the import).
   A 3B model should train within 12 GB; not run here. Into the app: the LoRA merged into
   the model and exported with `scripts/export_llm_onnx.py`, one model per style; or
   adapters loaded on one base model, if our ORT GenAI version has them (to check).
3. Style and image together, two routes:
   - two stages: a stock vision model describes, the trained text LLM writes the caption
     from the description (and the prompt). Training stays text-only. Try first.
   - one vision-language model trained on image-and-caption pairs: reacts to what is
     really in the picture, but pairs are harder to gather and the export has several
     parts.

The examples decide the result more than the training. Sources: captions collected by
Guillaume (with their images for the one-model route), and the app's own use, each
caption picked or corrected being saved as an example for a later training.

Experiments, in order, each looked at before the next:

1. Examples in the prompt, current model, ten gallery images with their prompts.
2. The same with a vision model's description added: does knowing the image change the
   captions?
3. Only if 1 and 2 fall short: a LoRA on a few hundred examples, compared side by side.

Further out, same pieces: the LLM writes a short story as a series of captions and each
caption becomes the prompt of its image.

## Sliders: a typed value beside each (decided 2026-12-08, nothing designed)

A slider is moved with the mouse only: no slider takes the keyboard (QA pass 18 tried
the arrows on the hires scale), and a value between two steps cannot be set by hand
(a hires scale of 1.125 comes back by Reuse only). Decided: no arrow keys on a slider
(it would need a focus for each, a visible ring and a Tab order through the rail);
a field beside the slider where the value is typed, as the size, the seed and a
LoRA's strength already have, and as other tools pair each slider with a number.

- To decide when it is taken up: every slider or the ones where a precise value
  matters (hires scale, Edit strength, control strength, CFG); whether a typed value
  may fall between two steps of the slider.
- Escape in such a field puts the value of before back, as in the size fields (kept
  as it is, 2026-12-08: Escape cancels an edit).

## From the comic-strip tests (wishlist of 2026-12-05)

Four comic strips were made on Windows with the headless CLI (robot gardener and elf
storybook on juggernautXL, an anime elf in 5 panels on animagineXL, the last one
re-rolled, fixed by inpainting, upscaled and lettered). The list of what was missing is
`scripts/FEATURE_WISHLIST.md` in the app's folder on the share
(`shared_vm/image-generation-windows-cuda-genai/`); it is not in the repo. Its ranking
is by the time each feature would have saved. Below is what is not built yet; nothing
is designed, nothing is decided.

- **Comic layouts** (no. 9): panel templates. The sizes that are not square are built
  (docs/10_pipeline/image_size.md).
- **A mask from a click or a word** (no. 10), e.g. "armor": a segmentation model. Five
  masks were made by hand with colour thresholds; the first one also took the hair and
  the face. Recolour is only as good as its mask.
- **Lettering** (no. 15): speech bubbles, sound effects, panel borders. Done with
  Pillow for the strip, three rounds to place (a bubble cut off, a sound effect cut
  off, a bubble over an eye). Goes further than the single line of the Caption section.
- **"Only the masked area"** (no. 5): soft halos around the inpainted areas. Under
  "Inpainting and outpainting" above.
- **Reusable character**: IP-Adapter is its no. 1 (face and outfit drift in every strip,
  two inpainting passes for one outfit), a character LoRA trained from about 10 good
  panels its no. 7, the hand repair a part of its no. 6 (a third arm in one version).

Its suggested order, for what is left: IP-Adapter first, then the rest (the prompt per
region, its no. 3 and second in that order, is built:
docs/10_pipeline/regional_prompt.md).
