# Roadmap

Planned features and reworks: only what is not built yet. Things to fix or to look at
are in `backlog.md`, things built but not checked yet in `qa.md`. Ideas that are not
decided yet are in `ideas.md`. What is built is described in `docs/`. The revisit of
the window (the new frame, the toolkit, the order of the work) is in `roadmap_ui.md`.

The sections are in no order of priority. Where a feature is partly built, one line
says what exists and the rest is what is left: when a feature is built, its section is
cut to that in the same commit (the decisions that hold go beside the code or in
`docs/`), and what a trial found stays only while it helps what is left. The experiments on reusable characters
are trials, not planned features.

## ControlNet: what is left

Built on SD 1.5 and SDXL for edges, pose and depth, in the window and headless, with
the import of a ControlNet file.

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

Built with a fixed matrix per family, no model.

- If wanted: a tiny VAE (TAESD) for a sharper picture.
- On SDXL the colours of the preview are greyer than the final image, the composition
  is right (QA pass 14): the fixed matrix of that family to look at, or TAESD above.
- The frames kept as a process animation: with "Animated output" below.

## Generation data: what is left

Each PNG records what made it; Info shows it and Reuse puts it back.
Decided with it: our own JSON record plus the
`parameters` text other tools read; no database for now, the file is the only record.

- Reuse restores the seed with the lock on (Guillaume, 2026-12-04). Set aside for now: a
  "this seed for the next image only, then random" state, which would need a third seed
  state next to locked / unlocked.
- Reuse on an image made with Edit restores prompt and settings only. Re-entering Edit on
  the source image (which may be gone) is a separate piece.
- Drop an image on the window. (The `parameters` text of other tools is read since
  2026-12-10, PNG only: JPEG / WebP keep theirs in EXIF, ComfyUI a graph.)
- Read the generation data of more sources than the A1111 `parameters` text (asked by
  Guillaume on 2026-12-11, after QA pass 35b; nothing designed). What sent it: a PNG
  from Civitai whose `parameters` text is a JSON object (`prompt`, `negative_prompt`,
  `resolution`, `guidance_scale`, `num_inference_steps`, `sampler`, `seed`, `Model`,
  `style_preset`, `use_upscaler`), which Info, `info` and Reuse answer with "No
  generation data in this file"; it looks like the output of the Animagine demo page
  (not checked), a copy is in `qa-report-35b\tmp\I4_civitai_parameters.txt` on the
  share. The other forms known: the EXIF of a JPEG or a WebP (the A1111 text in
  `UserComment`, what most Civitai downloads are), ComfyUI's graph (`prompt` and
  `workflow` chunks), NovelAI's JSON (`Comment` chunk). To decide then: which sources,
  one reader per source behind the one that exists (`src/gallery/ParametersText`), and
  what Info says of a file whose data is there in a form the app does not read (today
  the same line as for a file with none). Until then the check of `qa.md` "An image
  made by another tool" stays owed, with a PNG in the A1111 form.
- Gallery search, variations and a job queue would build on the record.

If a database comes later (Guillaume was considering one): the PNG stays the source of
truth (it survives a copy, a move, a delete outside the app) and the database is an index
rebuilt from the files, for search and filters over many images. The gallery is a flat
scan today (`OutputGallery`); a database only pays once that scan or the search is too
slow.

## Inpainting and outpainting: what is left

Built: a painted mask, its fills and soft edge, an Edit at the size of its source, an
image extended on its sides.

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

Built: a painted area given a new colour with its lighting kept.

- Following the lightness of the typed colour too. Today the lightness of the area is
  kept, so a dark colour comes out lighter than typed (`#1a2f6b` gives a periwinkle,
  QA pass 16, F1). To find: a switch, or a part of the typed lightness, without losing
  the folds and the light.

## Upscaler: what is left

Built: the Upscale button (x2 / x4), the choice of the upscaler in the window (the `v`
button beside it) and of its folder in Settings (2026-12-10), the hires mode "Upscaler" and its question,
`upscale`.

- The Upscale button keeping an SD 1.5 model loaded when there is room (the hires mode
  shows it fits), instead of always releasing it. The same point is under "GPU memory:
  deciding on what is detected".
- If wanted: a recommendation of the upscaler from the image's SD model (the tags are
  there for it).
- The hires mode has not been run on other styles than one portrait and the QA images.

## Few-step LoRAs: what is left

Built: the LCM sampler, the SGM uniform schedule, one UNet run per step at CFG 1.

- To find out: Hyper-SD and DMD2 LoRAs (not tried); how a few-step LoRA behaves beside
  a style LoRA, with hires, Edit, inpainting and ControlNet.
- Undecided: the settings proposed when a few-step LoRA is ticked (today the user sets
  sampler, schedule, steps and CFG; LCM on another model gives a blur with no warning);
  DPM++ SDE, the sampler some Lightning checkpoints name.

## LoRA formats: what is left

Built: LoRA and LoCon (convolution layers).

- LoHa and LoKr are not applied; the log names them.

## LoRA trigger words: what is left

Built (2026-12-10): a `words` mark on a LoRA of the list opens its words beside it, a
click copies one: the exact word of a LoRA trained in the app, the 12 most used
training tags of a LoRA from elsewhere, as a hint.

- A click that puts the word in the prompt (where in the prompt is to decide).
- The warning "a ticked LoRA's trigger word is not in the prompt" of `ideas.md`,
  "Checks before generating".

## Long prompts: what is left

Built: up to three chunks of 75 tokens, `BREAK`, the count on the card.
It is compatibility with long and copied
prompts, not a quality lever: chunks do not see each other, and more text means less
weight per word.

- If wanted: more than three chunks (longer texts have not been run), showing on the
  card where a chunk ends.

## A prompt per region: what is left

Built on SD 1.5 and SDXL, headless and in the `REGIONS` card, and seen on Windows in QA
pass 20. The regions say which text counts where;
the model still chooses where it draws. In the order to take them:

1. **Placing what is not a person.** With a pose the traits stay with their figure (6
   of 6 in QA pass 20), and a pose cannot place a wolf. Found on 2026-12-08: with the
   depth or the edges of an image that has the layout, an elf and a wolf are in their
   place at every seed (SD 1.5 15 of 15, SDXL 3 of 3; the regions alone 5 of 7 and 2
   of 3), and the regions keep the traits of one off the other, which the depth with
   one prompt does not. But a picture taken from a finished image wins over the text:
   its shapes and poses are kept (a knight asked on the depth of a cloaked elf is a
   cloaked figure). To try next, with nothing to build: a rough picture made by hand
   (grey shapes where each subject goes) as the depth image. If it places the subjects
   and leaves the rest to the text, what to build is a way to sketch where things go
   on the card.
2. **Three regions and the weight of the prompt alone.** Found on five seeds each on
   SD 1.5: three regions give all three subjects in 0 of 5 at 768 x 512 and 1 of 5 at
   1024 x 576; a base weight of 0.2 changes nothing and 0.4 loses a subject more
   often; regions that do not touch do not place better. So nothing to change in the
   weights. The method is known to place little and to lose or fuse subjects; its
   authors' answer is a "bootstrapping" phase in the first steps, not built here. To
   try, after point 1: that phase, and a subject drawn in its place by a second run
   with a mask. (The runs and the reading are in the doc of before:
   `git show a282991:docs/10_pipeline/regional_prompt.md`.)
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
saved with presets and images. Left:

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
description block. The training itself is built ("Training a LoRA" below); the card is not.

**4. Detailer.** Built for faces: a Detail button on a finished image and
`detail`, with the pose detector, the image's own model, prompt and LoRAs. Left:

- A face detector of its own, with a confidence slider (decided 2026-12-06, after QA
  pass 16). Today the face comes from the face points of the pose detector: the windows
  of a farmhouse were redrawn as a face (score 0.38), a helmet in pass 14 (0.51), so no
  threshold separates them from small real faces, and one face of seven comic panels is
  missed. To do: choose a small face model that exports to ONNX (the usual one in other
  tools is a YOLO face model, with a confidence of 0.3 by default), a decoder for it in
  `src/detect/`, a "Confidence" slider beside the Detail button and a flag on
  `detail`. To find out first: the scores it gives on the faces of 20 to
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
  is tuned until then. Seen again in QA pass 36 (J4, build `328de9f`,
  `qa-report-36\img\J4_base.png` and `J4_detail.png`, zoom in
  `shots\J4_faces_zoom.png`): `Warrior_Couture` on `perfectdeliberate_v5SD15`, a
  face of 43x46 in a 512 image, its area of 91x91 redrawn at 512x512 at strength
  0.5 (the last 13 of 25 steps, from timestep 427) with the image's whole prompt;
  the eyes and the mouth came out softer than in the source. Two things to
  separate when it is looked at, neither tried: the LoRA (both cases have one), and
  a strength too low for a face enlarged 5.6 times.

**5. Guidance variants.** Not run. At each step the model predicts with and without the
prompt, and CFG is how hard the image is pushed from the second to the first; a hard push
follows the prompt but burns contrast and colours. Variants that change only that
combination, so no export: the push applied in the middle steps only, a rescaled push
(this one exists: `--cfg-rescale`), a projected push.
To find out with the golden harness prompts: is the burnt look gone at high CFG, on
SD 1.5 and SDXL. If yes, CFG stops being a setting to worry about.

Related, not experiments of this group:

- Two characters in one scene: traits bleed from one to the other. Built: a prompt per
  region of the image, which keeps them apart
  when a pose places the figures.
- A reference image instead of a LoRA (IP-Adapter family): one image, no training, but a
  re-export of every model. The expensive route here. The comic-strip wishlist ranks it
  first (last section).
- The new models may do this natively: FLUX.2 klein is said to take reference images and
  an instruction ("put this character in a café"). Not verified for the 4B version; to
  check first in the klein spike below, because it would change the weight of that spike.

## Training a LoRA: what is left

Built for an SDXL model: the Train screen, the app's own trainer, the sheet of the
epochs, "Try it" and `train start`, passed on Windows in QA passes 28 to 33.
Measured on a 12 GB card with 23 images: 2,300 steps in about 34 minutes, 7.8 GB on
the card, about 7 GB of system memory while loading; a sheet of ten images in about
five and a half minutes. The decisions that hold are in `docs/ui.md` ("Train screen");
the plan as it was written, with every trial and figure, is this file at `f79a66f`.

- Not tried: another dataset, another rank or learning rate, a computer with less
  memory, an outfit or a style (the style preset's numbers are not decided).
- Not known: which length suits how many images, and from how few or how many times
  seen a warning should be said; none is written.
- Later, not designed: a tagger model that writes the captions from the images (the
  usual way of training tools; a model to ship and a list to correct); SD 1.5; carrying
  on a run that was interrupted.
- Later: a slider LoRA, trained from a pair of prompts ("flat light" / "dramatic
  light") and no images, used as a slider in the window. Another training method; an
  experiment of its own.

## Revisit the LLM prompt enhancer

Enhance does not give dependable results with the current model and prompt, so it is to
be thought over as a whole (model, system prompt, answer format, what the app does with
the answer) rather than patched finding by finding. Nothing is designed yet. What the
last QA pass showed is the starting point (QA pass 12, section A, build `0ca1c08`,
`shared_vm/qa-report-12/report.md`). Four things, seen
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
   What an agent can call today, as commands without the window (2026-12-11):
   `generate` (with img2img, inpainting, outpainting, regions, ControlNet, hires,
   `--from-image`, `--preset`), `sequence`, `upscale`, `detail`, `recolour`, `sheet`,
   `enhance`, `info`, `detect`, `canny`, `list` (what is installed, `--json`), `import`,
   `delete` (to the trash, `--undo`), `train start / list / delete`, `gpu-info`,
   `python-env`. Missing: anything of the window's state (what is selected, the prompt
   on screen).
   The command line's flags are a table that says which flags exist and how many
   values each takes, not what each sets: every runner reads its flags one by one
   (`argValue`), so the help and the parsing can drift, and a tool's description cannot
   be made from the table. To do with the tool layer: a setter per flag in the table,
   into the request (`generate`'s flags already fill a `jobbuilder::Request`). From the
   audit of 2026-12-10 (H5); nothing designed.
   A decision to look at again with it: the command line applies a LoRA whatever the
   model's LoRA capability says, on purpose (`addLoras`'s comment,
   `src/headless/GenerateFlags.cpp`), where the window leaves it out. With an agent
   driving commands, the same job should give the same image from the window and from
   a command: the exception is better as a named flag of the request than as a
   difference of path.
2. **A test set**: about 200 requests with the calls expected for each. Without it no
   model can be chosen and no training can be judged.
3. **What a follow-up changes.** "Anime style" keeps everything and changes the style:
   an edit of one block of the prompt in blocks (Character, Outfit, Pose, Scene,
   Lighting, Style). To settle: whether the agent always works on blocks, and what it
   does with a classic prompt (Classic → Blocks cannot sort a flat text today).
4. **The chat panel.**
5. **The online brain.** No HTTP library is linked today (SFML, OpenCV, nlohmann json,
   ONNX Runtime only): one with TLS is needed on Linux and Windows; which one depends
   on the toolkit (`roadmap_ui.md` proposes Qt Network). No official Claude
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
or a character LoRA, above), "a cat and a mouse" is the prompt per region (built). An instruction model (the FLUX.2 klein spike below) would do "make it anime"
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
step, and the earlier it starts the more there is to learn from. The deletions are
written since 2026-12-11 (`trash/deletions.jsonl` of the output folder, each line with
the image's generation data); the generations are not.

## GPU memory: sessions that give back what they took (decided 2026-12-06)

Built on 2026-12-07 and passed on Windows in QA pass 18: one CUDA pool shared by all
the sessions of a model, giving its free memory back after the last decode of each
image and after the encode that starts a hires second pass; the harness mode that makes
several runs in one process (`sequence`). The plan as it was, with the cause and
the steps tried and dropped: this file at `f79a66f`; the figures: `backlog.md` at
`218c65f`, High item. Left: the steps below, each measured over several sessions (one
session proves nothing):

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
of the shared pool with `sequence`, the ones that can change pixels
checked against the goldens). Today the CUDA sessions run with ONNX Runtime's
defaults, the shared pool and its give-back; the upscaler alone uses the `Heuristic`
cuDNN search.

7. The CPU threads of the CUDA sessions not spinning: built 2026-12-10
   (`allow_spinning` = 0 on the sessions on the card, `SdLoader.cpp`). On Linux with
   `sd15_smoke.txt`, 3 sessions × 3 repeats: the same seconds per step (0.087 / 0.088
   base, 0.225 / 0.226 hires), 13 % less CPU time (48.6 s to 42.4 s), mostly load, so
   the gain during the steps alone is not isolated; the CPU was at 114 % before, far
   from a core per thread. Left: the CPU during a long generation on Windows (`qa.md`);
   fewer than the 16 threads only if that still shows a load.
11. The ControlNet's corrections kept on the card: today each step copies them to the
    CPU and back to the card for the UNet (on SDXL about ten tensors, tens of MB, twice
    a step). ONNX Runtime's I/O binding keeps them there. A few % on ControlNet runs.
12. NHWC convolutions (`prefer_nhwc`): better use of the tensor cores in fp16; ONNX
    Runtime has to be built with them, not confirmed for the 1.24.4 package (a probe).
    Changes pixels.

A choice, not a setting: a cap on the shared pool (`max_mem`, e.g. the card less 1 GB),
so that a run too large stops with "out of memory" instead of spilling and crawling, and
leaves room to Windows. Not built: decided 2026-12-08, the app recommends the driver's
"Prefer No Sysmem Fallback" for the exe instead (the feature guide), which QA pass 19 measured; the cap is to try only if that proves not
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
to loosen or remove after these steps.

## GPU memory: deciding on what is detected

The app reads the memory of the graphics card (NVIDIA only) and shows it. What it is for:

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
that build and run on it: an SD 1.5 generation; one with `--controlnet-dir <folder>
--control-image <edges.png>`; a run where the UNet fails on the card, to see the
fallback to the processor; the window. Known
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
  1.30; every build is on 1.32.0 since 2026-12-08). Also: does the 4B version take reference images
  (a character put in a new scene, see the experiments above), and do the exports keep
  that input.
- If the spike passes: txt2img-only integration, rough estimate 2–3 weeks.
- What a third family touches in the code (read on 2026-12-10, nothing run): the table
  of `src/family/ModelFamily.hpp` (a third row, and `modelfamily::of`), every
  `ModelType` ternary of `src/sd` (the pipeline's branches), the registry's
  `rebuildFromFolders`, `lora_catalog::Family`, `controlnet::forModel`, the two-family
  rules of `imagesize::fitFamily` (`otherFamily`) and of the CONTROLNET card (the two
  slots of `controlnet::CardState`), Reuse's family rules. The separate pipeline is a
  `Pipeline` interface chosen by the family, with SD's as one implementation, so that
  `runPipelineImpl` is not branched.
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

Needed whatever the route: an animation writer and an animated viewer where the image is
shown and in the gallery (which scans `.png` / `.jpg` only today); the viewer depends on
the toolkit (`roadmap_ui.md`). Consider animated WebP next to GIF:
GIF is limited to 256 colours and smooth gradients will band.

Not the goal, but nearly free once the writer and viewer exist: a process animation (a
frame every N denoising steps, or an interpolation between two seeds or prompts).

## Caption: text on an image or GIF (nothing designed yet)

Add a line of text (a name, a title) on a generated image, and on an animation once those
exist. No model involved: the text is drawn by the app and the result saved (with what
depends on the toolkit, `roadmap_ui.md`). To settle:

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
   the model and exported to ONNX (`scripts/export_llm_onnx.py` did it; removed on
   2026-12-10, a new exporter is needed if this goes ahead), one model per style; or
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

## Sliders: a typed value beside each (decided 2026-12-08; the rule built 2026-12-13)

Built on `qt`, with no slider of a screen on it yet: the rule (`slider::Value`,
`src/slider/SliderValue`, with its domain test) and the component of the Qt window
(`Slider.qml`, on the page of `window --debug-components`). Decided with Guillaume on
2026-12-13: every slider has the field; a drag goes to a step and a typed value may
fall between two (a hires scale of 1.125); a value outside the range goes to its
nearest end; what is not a number puts the value of before back; a comma is a decimal
point; no arrow keys on the slider itself (2026-12-08), Escape in the field puts the
value of before back.

- Left: each slider of the screens is that component (hires scale, Edit strength,
  control strength, CFG, the brush), as its screen is built (`roadmap_ui.md`, steps 4
  and 5). The SFML window of `main` keeps its sliders as they are.

## Cards that say what happened (asked 2026-12-10, nothing designed)

A card that appears for a time and goes by itself: green for something done, red for
an error. Asked after QA pass 34, where `Delete` on the training page removed a
training and its LoRA and the page said nothing, while the block of the last training
("The training is done ... it is in the LoRA list") stayed for a LoRA that was gone
(`qa-report-34`, E9). Today each screen has its own line of text for this, drawn in
red on the training page whatever it says, so a confirmation has no place.

- The first use is the removal of a training: what was removed, with the number of
  files and the size, in the words `train delete` prints. The block of the last
  training goes when that training is the one removed.
- The title of a failure names the job, and a refusal is not a failure: today every
  job of the Generate screen ends under the one title "Generation failed"
  (`JobOutcome::kFailedTitle`), a failed Upscale and a Detail refused before its start
  included (QA pass 35b, I3: a Detail on an image whose LoRA is gone; the text under
  the title was right).
- To decide when it is taken up: where the cards are drawn and how long they stay;
  whether an error stays until it is closed; several at once; which of today's lines
  become cards (a refusal that names a field may be better left beside it); one place
  for all the screens.

## The log: rotation, and what hangs on it (asked 2026-12-12, decided 2026-12-13, nothing built)

Asked by Guillaume after QA pass 35b: the logs are to be improved, with a rotation
among other things. Today there is one `Image_generator.log`, emptied at each start of
the window and at the first log line of each command; a second instance writes
`Image_generator.<pid>.log`, never removed; no size limit. What that cost in pass 35b:
the window's log of a check (K5) was gone when a command ran after the window closed;
16 `<pid>` logs piled up in the app's folder; the crash on close left no `[CRASH]` line
(`backlog.md`). Decided by Guillaume on 2026-12-13, as proposed by Claude: the five
parts below, A first and alone (a fault of today), then B to E together.

**A. A lock on what is protected, and the instance claim apart from the log** (first,
its own commit). The fault, read in the code and not tried: "am I the first
instance?" is answered by the opening of the log (`Logger::isPrimaryInstance`, true
until then), and a command opens its log at its first line, after
`model_store::repairAtStart` (`CommandLineMain.cpp`): a `generate` beside a window
that re-imports a model would remove that import's `.staging` folder. The busy-card
text of a command (`BusyCard.hpp`) asks too early in the same way (J1 of pass 35b: no
"Another Image Generator is running"). And the question is not the right one: the
cleanup needs "is an import running?", which the order of starts does not tell (a
second window beside an idle first could clean; a window started while a command
imports may claim first).
- An import holds a lock on the model store for its whole run (a lock file with
  `flock` on Linux, a named mutex on Windows: the system lets it go on a crash, as
  `claimLogFile` today); `removeUnfinishedImports` tries it without waiting and, when
  it is held, touches nothing and says so in the log. The rule of `ModelStore.hpp`
  changes to this.
- The instance claim is taken first in `main()`, before the logger and any command;
  only the busy card and the log's header read it.
- One headless lock type for both (`platform::ExclusiveLock`: try, held for a scope or
  the process). Tests: a second holder refused, the lock free after its holder.
- Until A is built: no command beside a window that is importing.

**B. One file per run, in `logs/` beside the executable** (the app is portable and the
QA reads the share; not the user's folder).
- Named `logs/<YYYY-MM-DD_HH-MM-SS>_<kind>_<pid>.log`: `window`, or the command's
  name (`generate`, `import`...). The time sorts them, the kind says which run, the
  pid keeps two of the same second apart. No file is ever written over.
- `Image_generator.log` and the `.<pid>.log` names go (the question "which is the
  latest?" has no answer with processes side by side).
- `help`, `--version` and a refused command line still write no file (the open at the
  first line stays).
- The header gains the pid and, from A's claim, whether another instance runs. A
  command's last line on the console is the path of its log.

**C. What is kept**, at each start, after the claim: the 30 newest files, none older
than 14 days, 200 MB in all; the 5 newest always, whatever their age (a QA pass after
a month away keeps its logs). A file in use is never removed: on Linux each carries
its writer's `flock`, on Windows the removal of an open file fails (opened without
`FILE_SHARE_DELETE`: to verify on Windows) and it is passed over. The rule is headless
(names, days, sizes and in use in, the files to remove out): a `domain_tests` area,
with the names of B.

**D. A size per file that keeps the start and the end.** At 20 MB a run goes on in
`<name>.tail.log`, which starts again each time it is full: the start of the run (the
build, the settings, the load) stays in the first file, its last 20 MB in the second.
40 MB at most for one run.

**E. The crash on Windows.** A `SetUnhandledExceptionFilter` handler beside the
signals (`std::signal(SIGSEGV)` may not see an access violation from another DLL: CUDA,
ONNX Runtime, the driver): the `[CRASH]` line with the exception's code and the module
it came from, and a minidump in `logs/` (`MiniDumpWriteDump`, `dbghelp`; a few MB a
crash), which lets a crash as the one of 35b be read after it. Seen only by a QA pass.

What holds and stays: the form of a line, the tags of a job, a flush per line, Qt's
messages in the log, a command printing its log on the console, the second line naming
the build. Out of it: the Python logs (`train.log`, `python_env_setup.log`) in their own
folders.

When built: `docs/feature_guide.md` (the log's row, the command line), the QA prompt,
CLAUDE.md (the log's name under the build commands), this section cut to what is left.

## From the comic-strip tests (wishlist of 2026-12-05)

Four comic strips were made on Windows with the headless CLI (robot gardener and elf
storybook on juggernautXL, an anime elf in 5 panels on animagineXL, the last one
re-rolled, fixed by inpainting, upscaled and lettered). The list of what was missing is
`scripts/FEATURE_WISHLIST.md` in the app's folder on the share
(`shared_vm/image-generation-windows-cuda-genai/`); it is not in the repo. Its ranking
is by the time each feature would have saved. Below is what is not built yet; nothing
is designed, nothing is decided.

- **Comic layouts** (no. 9): panel templates. The sizes that are not square are built.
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
region, its no. 3 and second in that order, is built).
