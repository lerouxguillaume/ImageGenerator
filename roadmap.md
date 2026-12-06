# Roadmap

Planned features and reworks. Things to fix or to look at are in `backlog.md`, things
built but not checked yet in `qa.md`. Ideas that are not decided yet are in `ideas.md`.

The sections are in no order of priority, except the first one, which is the last
feature built and waits for its check on Windows. Nothing below it is designed yet. The experiments on reusable characters are
trials, not planned features.

## ControlNet (built; the check on Windows is left)

Chosen as the next feature (Guillaume, 2026-12-04). Control the composition with an
image: a pose, a depth map, edges. All three are built from end to end on SD 1.5 and
on SDXL (edges on 2026-12-04, pose and depth on 2026-12-05). Nothing of it has run on
Windows: that is the QA round of `qa.md`. What is built, what is left and what is not
checked are said below, after how it works.

A ControlNet is a second network run next to the UNet at each step. It reads the control
image and gives corrections that are added inside the UNet. So:

- The UNet needs extra inputs for these corrections, and the exports do not have them.
  No re-import is needed (trial of 2026-12-04, Python on the Linux CUDA box, no app
  code): the inputs can be added to the graph at load, as was done for the text length
  (docs/20_models/model_loading.md). The 12 skip connections of an SD 1.5 UNet (9 on
  SDXL) and the output of the middle block are each read directly by a `Concat` of the
  up blocks, so they are found from what those nodes read (not from names: they vary).
  A copy of `perfectdeliberate_v5SD15` with 13 inputs and 13 `Add` nodes added, each
  input with a default of zero, gives the six goldens exactly, LoRA combo included, with
  the app unchanged: one UNet session can serve runs with and without a ControlNet.
  The corrections land in the right places (2026-12-04, Python, fp32 graphs on the
  CPU, `dreamshaper_8` with the canny ControlNet exported by
  `scripts/export_controlnet.py`): the ControlNet in ONNX gives PyTorch's corrections
  to 2e-6, and the UNet fed with them gives PyTorch's output to 2.2e-6, where a wrong
  order of the corrections differs by 0.17 to 0.71.
  Not proven yet: the old static SDXL exports (dynamo), which do not keep the block
  structure in their names; Windows.
- One ControlNet model per kind of control and per family (SD 1.5, SDXL), each exported
  to ONNX by the Import dialog and kept in `controlnets/`.
- The control image has to come from somewhere: edges are one OpenCV call
  (`cv::Canny`, OpenCV is already linked), depth and pose need a small detection model
  each, or the user supplies the image.
- Memory: one more network next to the UNet. SD 1.5 fits in 12 GB. SDXL alone fills
  the card, so the text encoders (3.3 GB) leave it for the steps of a run with a
  ControlNet (measured 2026-12-04, docs/10_pipeline/controlnet.md, "SDXL").

Built on 2026-12-04, in the window (the CONTROLNET card) and from the headless flags
(docs/10_pipeline/controlnet.md): the
inputs added to the SD 1.5 UNet at load, the ControlNet's session, its run at each step,
`--controlnet DIR --control-image FILE --control-strength S`, and `--control-canny` when
the image is a photo (its edges are detected with `cv::Canny`). With the canny ControlNet
the image follows the control image, and one image matches the PyTorch reference (0.63
on 255 on average). It runs with img2img, inpainting, hires and a LoRA; hires above
about 640 px is slow with it on 12 GB (`backlog.md`).

The import of a ControlNet from the window was built on 2026-12-04
(docs/55_import/import_pipeline.md, "A ControlNet file"): the Import dialog recognises
a ControlNet file and exports it to `controlnets/`, and the card lists it without a
restart. A whole import has not been seen yet (`qa.md`).

Pose and depth were built on 2026-12-05 (docs/10_pipeline/detection.md,
docs/10_pipeline/controlnet.md): a detection layer (`detectors/<id>/`, the rules in
`src/detect/`, the models run on the CPU), DWPose for the pose and the small Depth
Anything V2 for the depth, `--control-pose` and `--control-depth`, and on the card
"Photo: detect the pose" / "Photo: estimate its depth" with a preview. On SD 1.5 and
on SDXL a run on a photo gives the pixels of a run given the drawn control image as it
is. Two limits found on the way are their own entries below: "Hands on a pose" and "A
pose detector for drawn characters".

Left to build:

- Tile and inpaint ControlNets, later, for hires and inpainting.

SDXL was built on 2026-12-04, evening (docs/10_pipeline/controlnet.md, "SDXL"): the
export of an SDXL ControlNet, the inputs added to the SDXL UNet, the run, the text
encoders released for the steps. Run on the Linux box with the two canny ControlNets of
the diffusers team: the mid-size one (545 MB) leaves 2 GB on a 12 GB card, the
full-size one (2.5 GB) fills it. Guillaume's concern for what follows (2026-12-04):
that depth and pose do not make memory use grow; one ControlNet is loaded at a time,
and mid-size ones are the direction to look at for SDXL. Measured on 2026-12-05 at
1024: the full-size pose ControlNet and the mid-size depth one both peak at about
11.9 GB on the card; the depth one runs in 28 s, the pose one in 46 to 61 s.

Not checked yet (`qa.md`): the import in the window, SDXL in the window, and anything
on Windows, where no ControlNet or detector code has run. Also not seen: a cancel while
a detector runs, and the card's `Detector` row (it needs two detectors of one task).

The first step was edges (canny) on SD 1.5, to prove the whole chain: export of the
ControlNet (`control_v11p_sd15_canny`, one file of 722 MB, in
`~/sd_models/controlnet_src/`), the corrections fed to the UNet, one image compared
with the PyTorch reference. It is done.

The export scripts were reshaped for this on 2026-12-04 (`export_common.py` split by
job, tests in `tests/scripts/`, docs/50_export/export_overview.md).

The generation code was reshaped for it the same day (docs/10_pipeline/pipeline_orchestration.md,
"Files" and "State"): the cached model holds no state of a run, so a ControlNet's
corrections are values of a step like the rest; the denoising loop and the hires pass
are their own files; the inputs of a UNet call are one named list, so 13 more inputs
are 13 more lines in one place and reach the GPU run and the CPU fallback alike.

## Image sizes (built 2026-12-05; the check on Windows is left)

The first of three classical features chosen on 2026-12-05 (Guillaume): sizes that are
not square, then a live preview during the steps, then a choice of sampler. Built:
five named sizes per family and any typed size (multiples of 64, within the family's
limits), in the window (SIZE card) and headless; an Edit runs at the size of its source
(docs/10_pipeline/image_size.md). No re-import: the models that take hires take other
sizes. The check is in `qa.md`; hires on a base that is not square is in `backlog.md`.

This closes two entries below: "Sizes that are not square" of the comic-strip
wishlist (the panel templates are still to do), and the first half of "Edit and
inpainting at the size of the source" (the run at the source's size; "only the masked
area" is still open).

Left, if wanted: outpainting now has the sizes it needs; a warning from the memory
detected on the large sizes.

## Live preview and samplers (designed 2026-12-05)

- Live preview: built on 2026-12-05 (docs/10_pipeline/live_preview.md). At each step
  the clean-image estimate of the loop, projected to RGB by a fixed matrix per family
  (no model), handed to `ResultPanel` and drawn above the progress box. The check is
  in `qa.md`. Left, if wanted: a tiny VAE (TAESD) for a sharper picture, and the frames
  kept as a process animation ("Animated output").
- Samplers: built on 2026-12-05 (docs/10_pipeline/scheduler.md). The noise levels and
  the step formula are two choices: DPM++ 2M (the default), Euler, Euler a; Karras
  (the default) and Normal; in the window, headless, in presets and in the generation
  data. Euler matches diffusers' own. The check is in `qa.md`. LCM and Lightning come
  with "Few-step LoRAs" below, built the same day.

## Arrow keys in the gallery (built 2026-12-06; the check is in `qa.md`)

Left and Right move to the previous and the next image, as in any viewer; Up and Down
move by a row in the grid view; Home and End go to the newest and the oldest. The keys
stay with a text field that has the focus. The gallery had the arrows long ago and lost
them in a rework of the window (`3479907`); QA passes 13 and 16 expected them.
docs/70_ui/ui_architecture.md, "Keys".

## Hands on a pose

Found while building the pose ControlNet (2026-12-05). The detector already gives the
21 points of each hand, and `--control-pose-hands` draws them in a headless run, but
the card has no switch for it and the drawing is not right yet: at the thickness used
from 1000 pixels the dots hide most of the lines, unlike the reference drawing.

- To do: the drawing compared with the reference at each thickness, then a "Hands"
  switch on the card (the card's settings and the generation data already hold it).
- To find out: whether the pose ControlNets in use follow drawn hands at all (the SD 1.5
  openpose one was trained with them; the SDXL one is to check), and whether it helps
  or harms when the hands are small in the image.

## A pose detector for drawn characters

Found the same day. DWPose is trained on photos: on seven anime panels its person model
found somebody in one, and the joints were then looked for in the whole image as one
person, which is right only when one figure fills the frame. Legs under a cloak come
out wrong.

- To find: a pose model trained on drawings, in ONNX or exportable, with a licence
  that allows the use. A download is Guillaume's decision.
- The layer takes it as one more folder in `detectors/` when its outputs are in a
  format already read (`yolox`, `simcc`); another format is one more decoder in
  `src/detect/`. The card already lets the user choose among several pose detectors.
- To decide by looking: the same panels through both detectors, side by side.

## Generation data in the PNG

Save what produced an image with the image: prompt, negative prompt, seed, steps, CFG,
size, model id, LoRAs and strengths, hires and img2img settings. Then, from the gallery or
`ResultPanel`: show them, and "reuse these settings" (later: drop an image on the window).
Gallery search, variations and a job queue would build on this.

Done on 2026-12-04: the data is written (docs/10_pipeline/generation_data.md), shown in
an Info column of the result panel, and put back in the settings panel by a Reuse button
(docs/70_ui/ui_architecture.md). Info and Reuse were checked on Windows (QA pass 13).
Decided with it: our own JSON record plus the
`parameters` text other tools read; no database for now, the file is the only record.

Left, if wanted:

- Reuse restores the seed with the lock on (Guillaume, 2026-12-04). Set aside for now: a
  "this seed for the next image only, then random" state, which would need a third seed
  state next to locked / unlocked.
- Reuse on an image made with Edit restores prompt and settings only. Re-entering Edit on
  the source image (which may be gone) is a separate piece.
- Drop an image on the window; read the `parameters` text of images made by other tools.

If a database comes later (Guillaume was considering one): the PNG stays the source of
truth (it survives a copy, a move, a delete outside the app) and the database is an index
rebuilt from the files, for search and filters over many images. The gallery is a flat
scan today (`OutputGallery`); a database only pays once that scan or the search is too
slow.

## Inpainting, then outpainting

Paint a mask on an image and regenerate only that part. Works with the models already
imported, no inpainting checkpoint and no re-export: the img2img path with, at each
step, the latents outside the mask replaced by the source image noised to that step.
Needs `vaeEncoderAvailable`, like img2img.

Done on 2026-12-04: the pipeline and the headless `--mask` flag
(docs/10_pipeline/inpainting.md), looked at on two SD 1.5 images. Chosen for now: a fixed
soft edge, the area filled from the source noised by the strength, no hires on an
inpainting run.

The brush was built the same day (Paint mask / Clear mask / Brush on the Edit card,
painting on the source image in `ResultPanel`); seen working once on Linux, the full
check is in `qa.md`.

- Left, seen on the first images: a small area (a face of 60 px) comes out soft, and at
  high strength the new content does not always continue what is next to it. The first
  is the "only the masked area" point below.
- To settle: mask blur / feathering at the edge, "only the masked area" at full
  resolution (crop, generate, paste back). What the area starts from: built on
  2026-12-05 as a choice between the image and its surroundings
  (docs/10_pipeline/inpainting.md), not yet judged on images; a plain colour and noise
  were added on 2026-12-06, and the soft edge can be set (`--mask-feather`, a slider),
  none of the three seen on an image yet (`qa.md`).
- Edit and inpainting at the size of the source (asked 2026-12-05, from QA pass 14, H7):
  today the source is resized to the model's size, so an Edit or an inpaint on a hires
  image (768 px on SD 1.5) comes back at 512 px and is no longer the source with only
  the masked part changed. To design: the run at the source's size (the hires path
  already denoises at other sizes; a model whose VAE encoder has a fixed size cannot),
  what the 12 GB card allows (SDXL above 1152 px does not fit), and for inpainting
  whether it is this or "only the masked area" above that comes first.
- Outpainting: built on 2026-12-06 (docs/10_pipeline/inpainting.md, "Extending the
  image"): `--extend`, a row on the Edit card, the extension in the generation data.
  The canvas is run whole, so it stops at the family's largest size (SDXL: 1536 × 1024)
  and needs a model that takes other sizes. Seen on one SD 1.5 and one SDXL image on
  Linux; the check is in `qa.md`. Left, if wanted: a drawing of the enlarged canvas in
  the result panel, an amount per side.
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
- A new subject in an empty area (wishlist no. 16), tried the same day: the subject is
  drawn but cut at the edge of the area, whatever the fill. It needs "only the masked
  area" above.
- Known limit of the method: seams and weaker coherence than a real inpainting model at
  high denoise. To judge on real images before polishing.
- The join, after QA pass 16 (2026-12-06): the soft edge of an extension faded a free
  redraw of 44 px of the source into the source, and an object across it came out as a
  ghost. Three levels were laid out; the first is built, the two others are for later,
  in this order:
  1. Built 2026-12-06, not seen on an image yet (`qa.md`): a graded soft edge. Each
     cell of the edge is held on the source for a part of the steps (soft inpainting,
     differential diffusion). No new model, no memory.
  2. An inpainting ControlNet: a ControlNet that is given the kept pixels and the mask,
     so the model knows what it continues. The app already imports and runs ControlNets
     and it works with any checkpoint. SD 1.5 first (`control_v11p_sd15_inpaint`); on
     SDXL there is no one reference file (to survey), and the memory is the obstacle:
     an extension to 1536 × 1024 is at 10 s per step without a ControlNet (`backlog.md`).
  3. An inpainting UNet (9 input channels: the image, the mask, the kept pixels): the
     best continuation, but a model of its own. To keep the style of a checkpoint the
     import would merge "inpainting minus base" into it, which needs two more downloads
     of several GB per family and another export. Costly for what it adds over 1 and 2.

## Upscaler (Real-ESRGAN family)

A real 4x (and 2x) upscale of a finished image by a small dedicated model, run in tiles so
there is no VRAM ceiling. What exists is in docs/10_pipeline/upscaler.md: three default
models with a description and tags each, the `upscalerDir` / `upscalerId` config entry,
the tiling rules (tested) and the code that runs a model. A trial run on six gallery images was looked at on
2026-12-04: the gain over a plain resize is not very visible (Guillaume), and the three
models differ by kind of image. Guillaume chose to finish the feature.

Left, in order, each built and checked before the next:

1. Done 2026-12-04: `Upscaler` next to the SD pipeline and the `--headless-upscale` flag.
   On the Linux CUDA build a 1024 px image takes 9 s with x4plus, in 2.3 GB of GPU
   memory, and the results match the trial run. On Windows (QA pass 13) it runs on
   CUDA: 2.5 s for a 512 px image, 5.9 s for a 1024 px one.
2. Done 2026-12-04, checked on Windows (QA pass 13): an Upscale button in
   `ResultPanel` with a x2 / x4 choice, on the generation thread, saved as a new file
   with the source's generation data and an "upscaled" entry shown by Info. The SD model
   is released before each upscale: next to a loaded SDXL model the card overflows and
   the upscale crawls. Not done: a field for the upscaler folder in the settings window
   (`config.json` only), and keeping an SD 1.5 model loaded (the hires mode shows it fits: 2.7 s next to the loaded model).
3. Done 2026-12-04, checked on Windows (QA pass 13): a third hires mode,
   "Upscaler", next to Pixel and Latent, with the configured upscaler (x4plus) on the
   GPU and the SD model loaded. When it is not expected to fit, a question at the click
   on Generate: on the processor, Pixel this time, or cancel. Checked headless with
   SD 1.5 (GPU and CPU routes, one portrait: sharper hair, beard and wool than Pixel,
   same run time). On Windows (QA pass 13): SD 1.5 at x2 without a question, 91 s
   against 77 s for Pixel and clearly sharper; SDXL at 1.1 asks the question and its
   three answers work (the upscale takes 105 s on the processor). Not run: other
   styles.

Later, if wanted: a choice of upscaler in the window (the description and tags are there
for it), and a recommendation from the image's SD model. The tile-and-blend code is close
to what the tiled VAE below needs.

## Few-step LoRAs

Built on 2026-12-05 (docs/10_pipeline/scheduler.md, "Few-step models and LoRAs"): the
LCM sampler, the SGM uniform schedule, one UNet run per step at CFG 1, a CFG slider
that moves by 0.1 below 3. Seen on the LCM LoRA (SD 1.5), the Lightning 4-step LoRA
(SDXL) and the Lightning checkpoint: 4 to 6 steps, the denoising about ten times
shorter. The check is in `qa.md`.

- To find out: Hyper-SD and DMD2 LoRAs (not tried); how a few-step LoRA behaves beside
  a style LoRA, with hires, Edit, inpainting and ControlNet.
- Undecided: the settings proposed when a few-step LoRA is ticked (today the user sets
  sampler, schedule, steps and CFG; LCM on another model gives a blur with no warning);
  DPM++ SDE, the sampler some Lightning checkpoints name.

## Long prompts (chunks of 75 tokens)

Asked after a tester's feedback (2026-12-04): the 75-token limit is too low. Built the
same day: a prompt is cut into up to three chunks, each encoded on its own and put end
to end for the UNet; `BREAK` ends a chunk; a prompt in blocks is cut between blocks; the
card shows tokens and chunks (docs/10_pipeline/pipeline_orchestration.md). No re-import:
the UNet's declared text length is freed in memory at load
(docs/20_models/model_loading.md). Weights `(text:1.3)` existed already.

Checked headless on the Linux CUDA build: the SD 1.5 goldens match exactly, and a
subject written past token 90 appears in the image on SD 1.5 and SDXL. Left to check:
`qa.md`.

Worth knowing: this is compatibility with long and copied prompts, not a quality lever.
Chunks do not see each other, and more text means less weight per word.

Later, if wanted: more than three chunks (longer texts have not been run), showing on
the card where a chunk ends.

## Experiments: a reusable character, placed in different scenes

Goal (Guillaume, 2026-12-04): build a character once, reuse it, put it in different
scenes. And the daily annoyance behind it: the prompt is one long line, so changing one
thing means finding it in the whole prompt. These are experiments: each one is tried and
looked at before anything is designed. None has been run.

**1. A prompt made of blocks.** Today a `Prompt` is a flat list (a subject, the other
tokens, the negatives; docs/85_prompt/prompt_dsl.md): nothing says "this is the outfit,
this is the place". Try blocks, each with its own field: Character, Outfit, Pose, Scene,
Lighting, Style. Changing the scene is then editing or swapping one block. Blocks are
saved and reused: a library of characters, a library of scenes, combined freely. Not a
run but a design trial: the DSL (blocks compile to the same string as today), the prompt
area, what presets become. It also gives the LLM a smaller job, proposing the content of
one block.

Started on 2026-12-04, as an option next to the classic prompt (Guillaume: "we should
still be able to use classic prompt"): a Classic / Blocks switch on the PROMPT card, six
fields, saved with presets and images (docs/85_prompt/prompt_dsl.md). Built, domain
tests pass, seen working in the window on Linux with SD 1.5; what is left to check
(Enhance, SDXL, Windows) is in `qa.md`. Found on the way: CLIP reads 75 tokens for
all the blocks together, and the exported UNets have a fixed text length, so a longer
prompt needs a re-export; the card now shows the token count. (Wrong on the second
point, see "Long prompts" below: the UNets take a longer text once the declared length
is freed at load.)

Left:

- The library: save a block under a name ("Mira", "rainy café") and pick it on its
  field. The part that gives "build a character once". To propose once the fields have
  been used.
- Enhance on a prompt in blocks (not offered today): the LLM filling one block belongs
  to the enhancer rework below.
- A character card carrying its LoRA and trigger word.
- Classic → Blocks cannot sort a flat text: it all lands in Character.

**2. Consistency ladder.** One character in five scenes, compared by eye at each level:

- text block only (expected: same hair, clothes and build, the face drifts);
- with a character LoRA (a downloaded one is enough for a first look);
- with the detailer of experiment 4 on top.

Tells how much each level buys, and whether the text block alone is ever enough.

**3. A LoRA from picked images.** The route to a character of one's own: generate many
images from the character block, pick about twenty that look like the same person, train
a LoRA on them. The character becomes a card: LoRA, trigger word, description block.
To find out: does the training fit in 12 GB (SD 1.5, then SDXL), how long it takes, and
whether a LoRA trained on generated images holds the face. Python, through the import
venv; training is new ground for this project, and one heavy run at a time applies.

**4. Detailer: the app repairs faces and hands.** A small detection model (ready-made
ONNX, to choose) finds faces and hands in the finished image; each area is regenerated at
high resolution and pasted back, with the mechanism of inpainting (above). For a
character, the face is regenerated with the character's block and LoRA only, which is
what keeps the identity when the face is small in a wide scene. Also a quality gain on
its own, for any image. To find out: detection quality on stylised images, visible seams,
time added per image.

Built on 2026-12-05 for faces (docs/10_pipeline/detailer.md): a **Detail** button on a
finished image and `--headless-detail`, with the pose detector already installed (no new
model), the image's own model, prompt and LoRAs, strength 0.5. Seen: smeared faces of 20
to 60 px come out readable on SD 1.5 and SDXL, no seam, 1 s per face on SD 1.5 and 5.5 s
on SDXL once the model is loaded; the face is found on six of seven comic panels. The
check on Windows is in `qa.md`. Left:

- A face detector of its own, with a confidence slider (decided 2026-12-06, after QA
  pass 16). Today the face comes from the face points of the pose detector: the windows
  of a farmhouse were redrawn as a face (score 0.38), a helmet in pass 14 (0.51), so no
  threshold separates them from small real faces. To do: choose a small face model that
  exports to ONNX (the usual one in other tools is a YOLO face model, with a confidence
  of 0.3 by default), a decoder for it in `src/detect/`, a "Confidence" slider beside
  the Detail button and a flag on `--headless-detail`. To find out first: the scores it
  gives on the faces of 20 to 60 px of the comic panels, drawn ones included.
- Hands: headless only (`--hands`). The boxes are not dependable on drawn characters and
  the gain on a photo is small. To think over rather than tune.
- The face redrawn with the character's block and LoRA only: waits for the block library.
- A setting for the strength in the window; a "detail every image" switch on a
  generation.
- A face detector of its own, if the pose detector misses too many faces on drawn
  images (one of seven panels here).

**5. Guidance variants.** At each step the model predicts with and without the prompt,
and CFG is how hard the image is pushed from the second to the first; a hard push follows
the prompt but burns contrast and colours. Variants that change only that combination, so
no export: the push applied in the middle steps only, a rescaled push, a projected push.
To find out with the golden harness prompts: is the burnt look gone at high CFG, on
SD 1.5 and SDXL. If yes, CFG stops being a setting to worry about.

Related, not experiments of this group:

- Two characters in one scene: traits bleed from one to the other. The usual answer is a
  prompt per region of the image (asked for by the comic-strip tests, last section).
- A reference image instead of a LoRA (IP-Adapter family): one image, no training, but a
  re-export of every model. The expensive route here.
- The new models may do this natively: FLUX.2 klein is said to take reference images and
  an instruction ("put this character in a café"). Not verified for the 4B version; to
  check first in the klein spike below, because it would change the weight of that spike.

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
or a character LoRA, above), "a cat and a mouse" is the prompt per region (last
section). An instruction model (the FLUX.2 klein spike below) would do "make it anime"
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

## GPU memory: sessions that give back what they took (decided 2026-12-06, nothing built)

The cause behind the High item of `backlog.md` and five of its Medium ones: the CUDA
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

In this order, each step measured before the next, over several sessions (one session
proves nothing):

1. A mode of the harness that makes several runs in one process. Today a headless
   process makes one run, so the slowdown from run to run is only seen in the window.
2. The VAE decoder and encoder built again after a run larger than the family's usual
   size. Aimed at: the decode of every 1024 px image at 7 to 8 s after one run at
   1536 × 1024 (QA pass 16), probably the SDXL extension at 10 s per step. The time to
   build them again is to measure.
3. A decode in tiles above a size (section "SDXL hires without the 12 GB ceiling"
   below; the upscaler already has tiling rules). It changes pixels near the joins, so
   only for the sizes that are slow today.
4. The UNet between the two passes of hires, last and the least sure. Loading a model
   takes 10 to 15 s (docs/20_models/model_cache.md), so building it again only pays when
   the pass would spill; first the give-back option on the UNet alone, which was not
   tried.

Waiting on this (decided 2026-12-06): a warning on the SIZE card for the sizes slow on
12 GB (section below, point 3) is not built before these steps; to see again after
them. Not waiting: the line under the hires slider that gives the size of the second
pass and warns when it is heavy for the card (`backlog.md`, Medium), to loosen or
remove after these steps.

## GPU memory: deciding on what is detected

The app reads the memory of the graphics card (NVIDIA only) and shows it: a meter in the
top bar, a line in the settings window, log lines (docs/00_overview/gpu_memory.md, done
2026-12-04, checked on Windows in QA pass 13). What it is for:

1. Done 2026-12-04: the question before a hires run in "Upscaler" mode
   (docs/10_pipeline/upscaler.md). The estimates behind it are rough (SD 1.5 5.5 GB,
   SDXL 11.5 GB, whatever the image size); to refine if the question comes up when it
   should not, or does not when it should.
2. The Upscale button: keep the SD model loaded when there is room, instead of always
   releasing it.
3. The SDXL hires scale: a limit or a warning from the memory detected, in place of the
   fixed clamp (section below).

Known limits: the figures are those of the whole card, not of the app; a check made
before a run is right in the clear cases and approximate near the edge, because the SD
model is loaded or grows afterwards. Cards that are not NVIDIA are not read.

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
  1.30, we build against 1.24.4). Also: does the 4B version take reference images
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

- From the prompt: known for images made in the app (and kept with the file once
  "Generation data in the PNG" exists). No new model. It does not see what came out.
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

## From the comic-strip tests (wishlist of 2026-12-05)

Four comic strips were made on Windows with the headless CLI (robot gardener and elf
storybook on juggernautXL, an anime elf in 5 panels on animagineXL, the last one
re-rolled, fixed by inpainting, upscaled and lettered). The list of what was missing is
`scripts/FEATURE_WISHLIST.md` in the app's folder on the share
(`shared_vm/image-generation-windows-cuda-genai/`); it is not in the repo. Its ranking
is by the time each feature would have saved. Below is what this file did not have
yet; nothing is designed, nothing is decided.

- **A prompt per region of the image** (its no. 3). Two subjects in one frame, the elf
  on the left and the wolf on the right: the wolf is missing from one panel, and "like
  an umbrella" gave real umbrellas in another. Until now one line under the reusable
  character experiments.
- **Sizes that are not square, and comic layouts** (no. 9). Every panel was a 1024 px
  square: no wide establishing shot, no tall action panel. `--width` / `--height`
  exist, but a size whose latent differs from the model's goes back to the model's
  size with a warning (`applyRequestedSize`, the exported UNet has fixed sizes). So
  this starts at the export. Panel templates come after.
- **A mask from a click or a word** (no. 10), e.g. "armor": a segmentation model. Five
  masks were made by hand with colour thresholds; the first one also took the hair and
  the face.
- **A contact sheet per batch** (no. 11): one image with all the versions side by side.
  About ten were built by hand to compare versions. No model, CPU only. Built on
  2026-12-06, for a batch and for any images marked in the gallery
  (docs/10_pipeline/contact_sheet.md); the check on Windows is in `qa.md`.
- **A run from the settings saved in an image** (no. 13), e.g. `--from-image x.png
  --seed +1`. Built on 2026-12-05 (docs/90_debug/golden_harness.md, "Headless flags");
  no image made with it yet, the check is in `qa.md`.
- **The same flag names in every headless mode** (no. 12): `--headless-upscale` took
  `--in` / `--out` only. Built on 2026-12-05: `--in` / `--input` and `--out` /
  `--output` everywhere.
- **An attempts log** (no. 21 of the update of 2026-12-06): which seed, strength and fill
  gave a pick, and what it was built on. Built on 2026-12-06 from what each PNG already
  records: a `HISTORY` in the Info column and `--headless-info --chain`
  (docs/10_pipeline/generation_data.md); the check is in `qa.md`.
- **A colour change that keeps the lighting** (no. 18 of the update of 2026-12-06): three
  inpainting tries for a dark blue coat under lava light came out brown or red. Built on
  2026-12-06 as a pixel operation on a painted area (docs/10_pipeline/recolour.md), not
  yet tried on such a scene (`qa.md`). It is only as good as its mask (no. 10).
- **Lettering** (no. 15): speech bubbles, sound effects, panel borders. Done with
  Pillow for the strip, three rounds to place (a bubble cut off, a sound effect cut
  off, a bubble over an eye). Goes further than the single line of the Caption section.

What it adds to sections that exist:

- Inpainting, "what fills the area at high denoise" (its no. 4, in its first tier): a
  fill of the masked area before the run (noise, a plain colour, or the blurred
  surroundings). Without it one panel kept redrawing a white slash at strength 0.95
  and a sock fix erased the leg; a fill made by hand solved both. Feathering and "only
  the masked area" (no. 5): soft halos around the inpainted areas.
- ControlNet: pose (OpenPose) is its no. 2. A bow being drawn was readable only after
  8 re-rolls; canny at strength 0.2 kept the old pose.
- Reusable character: IP-Adapter is its no. 1 (face and outfit drift in every strip,
  two inpainting passes for one outfit), a character LoRA trained from about 10 good
  panels its no. 7, the face and hand repair its no. 6 (a third arm in one version).
  The face repair is built (the detailer, experiment 4 of the reusable character).
- Its no. 14, a ControlNet run of 208 s against 103 s with only the strength changed,
  is very likely the SDXL card overflowing (`backlog.md`, High), not the strength.
- Its no. 8, prompts over 77 tokens, is built (chunks and `BREAK`).

Its suggested order: IP-Adapter, OpenPose and the mask fill first (about 70 % of the
retries of the anime strip by its estimate), then the prompt per region, then the rest.
