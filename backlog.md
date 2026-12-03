# Technical Debt Backlog

## High Priority

- Split cached model state from per-run mutable state in the SD pipeline.
  Today `ModelManager` returns a shared `GenerationContext` that is mutated during each run
  (guidance, embeddings, time ids, latent shape, `run_opts`). This blocks safe concurrent
  generation and makes future background work fragile. Introduce an immutable `LoadedModel`
  for sessions/config/tokenizer-facing assets and a fresh `RunContext` per generation.

- Re-import in place is not atomic.
  (`ModelImporter.cpp`, `import_plan`) Ids are now collision-safe and `--resume` only reuses
  components of the same checkpoint that finished exporting. What remains: re-importing an
  existing model re-exports over its files while it may be loaded, and a cancelled or failed
  re-import leaves the registered model half-replaced until the next successful import. Export
  into a staging directory and swap on success; needs testing on Windows with the model's files
  open. Also still true for models imported before fingerprints: a different file with the same
  name overwrites them once.
  Seen in QA pass 4 (E5): cancelling a re-import during verification left the registered
  model's `model.json` with no `verification` / `capabilities` blocks.

- The quality of an exported SD 1.5 UNet depends on the checkpoint; nothing detects it.
  (QA Dec 2026, passes 2 to 7) Same exporter, same settings, `a photo of a cat`, 512:
  - `perfectdeliberate_v5SD15`: clean, sharp. Hires x2 clean.
  - `hassakuSD15_v13`: fine, a little painterly. Hires x2 clean.
  - `anything-v5`: hazy; seed 1 gives a sepia window and no cat. Hires softens it more at
    each scale (1.25, 1.5, 1.75) and destroys it at x2, in pixel and latent mode.
  - `dreamshaper_8`: formless images at every seed, no NaN (last-step eps about +-3.6
    against +-1.2 to 1.7 on the others). Reproduced in QA pass 7 with the pinned import
    packages, GUI and headless identical: deterministic, not a package-version effect.
  - `toonyou_beta6`: NaN at step 1 on every seed.
  Images and logs: `qa-report-7/img/` (`a_sheet_models.png`, `b3_sheet.png`).
  These were three entries (hires mosaic, haze, broken exports); pass 7 shows hires is
  not at fault (x2 is clean on two models) and the weak models are weak at 512 already.
  Cause not known. Ruled out: the VAE encoder (fp32 encoder tried and reverted; hassaku's
  fp16 encoder returns +-25 and its image is clean), the VAE decoder (fp32 since Dec 2026,
  haze unchanged), the hires pass, package versions, the cancel + resume of an import.
  Located (QA pass 8): the fp16 UNet. `dreamshaper_8` exported with an fp32 UNet
  (`IMAGEGEN_DEBUG_SD15_UNET_FP32=1`, debug switch in `export_onnx_models.py`) gives normal
  images at seeds 1 and 3 (`qa-report-8/img/a_sheet.png`), last-step eps +-1.3 to 1.6.
  Cost of fp32: 140 ms/step against 80, about 9.2 GB of VRAM against 5.9, files twice as
  large. Not a fix as such. The fp32 UNet exported in 35 s against 514 s: tracing the
  UNet in half precision on the CPU is what makes an import take 9 minutes.
  The 2026-12-03 conclusion "the half-precision trace is at fault" was wrong. `export_sd15`
  now traces in fp32 and converts to fp16 (`convert_graph_to_fp16`), which cut an import
  from 9 minutes to about 1.5, and on Linux all five models came out clean; but QA pass 9
  on Windows still got a formless `dreamshaper_8` and a NaN `toonyou_beta6`.
  Cause found 2026-12-03 from the pass 9 files: `onnx` 1.21.0 on Windows drops a trailing
  0x1A byte of a tensor when it writes the weight file, so one weight per affected tensor
  is wrong (docs/50_export/export_overview.md). The old exports show the same damage, and
  the fp32 debug export escaped it because fp32 weights rarely end with that byte. Which
  model breaks depends on which weight is hit: perfectdeliberate has 6 damaged tensors
  and looks fine. Every SD 1.5 VAE encoder imported on Windows has one damaged tensor.
  Done: pin moved to `onnx==1.23.2` (fixed upstream, same weight files as 1.21.0 on
  Linux, same image); `check_external_data_layout` fails an import whose weight file is
  damaged.
  Confirmed on Windows by QA pass 10 (`shared_vm/qa-report-10/report.md`): 9 of 30 weight
  files damaged before, 0 of 35 after re-importing the five SD 1.5 models and importing
  one new SDXL checkpoint (`dreamshaperXL_lightningDPMSDE`). All five SD 1.5 models give
  normal images (`dreamshaper_8` sharp, `toonyou_beta6` without NaN), LoRA 192 of 192,
  hires x2 and GUI image to image clean; the SDXL import gives clean images. An import
  now takes about 1:30 (SD 1.5) and 3:43 (SDXL).
  Left: the failure path of `check_external_data_layout` has not run on Windows (nothing
  was damaged). Whether the sepia softness QA saw on anything-v5 / hassaku before the
  padding-mask fix had a part of this in it was not looked at. The SDXL UNet is still
  traced in fp16.
  Detection: the import venv installs CPU-only `onnxruntime`, so `verify_model.py` skips the
  UNet forward on every machine; `model.json` records it (`verification.unet: "skipped"`,
  `verified: false`) and the dialog still says Done. A finite-output check would catch
  toonyou only; catching the others needs a comparison with the PyTorch UNet on one
  input, on a GPU (a GPU `onnxruntime` in the import venv, or a probe in the C++ app).

- The padding mask on the text encoders is gone; left to check.
  (2026-12-03) The app gave CLIP an attention mask with zeros on the padding (since
  `8f7073a`, May 2026). Every image was brownish and painting-like on SD 1.5 (what QA
  called the SD 1.5 haze), harsh on SDXL; diffusers gives the same look with that mask
  and bright photos without it (`~/sd_models/reference_2026-12-03/` on the dev box).
  Fixed: the mask is all ones on exports that have the input, and new exports have no
  such input (docs/10_pipeline/pipeline_orchestration.md). Both shapes give byte-identical
  images on SD 1.5 and SDXL; both golden sets were re-captured.
  Same day, SDXL only: the second text encoder (OpenCLIP-G) was padded with the
  end-of-text token where its reference tokenizer pads with id 0; on the padding
  positions its output was unrelated to the reference one (cosine 0.03 to 0.19). Now
  padded with 0 (`encodeTextSDXL`). Four prompts before / after on
  `juggernautXL_ragnarokBy`: no loss of quality, one image better
  (`~/sd_models/reference_2026-12-03/sdxl_padding_before_after.png`); SDXL goldens
  re-captured.
  On Windows (QA passes 9 and 10): the mask fix gives the expected look, and exports made
  by pass 10 have no `attention_mask` input on SD 1.5 and SDXL. The padding token is in
  the deployed exe (`d72bc97`) and SDXL images are clean, but nobody compared before /
  after there.
  Left: SDXL was compared before / after in the app, never with a PyTorch reference
  (a diffusers SDXL run needs about 14 GB of RAM on the CPU); presets and seeds give
  other images than before.
  A re-export of only the two SDXL text encoders took 15 GB of RAM on the dev box (the
  whole pipeline is loaded first): a full SDXL import there may not fit in 19 GB.

## Medium Priority

- NaN batch-skip is only proven for UNet failures.
  (QA Dec 2026) A failed (NaN) image is skipped and the batch continues, but this was never
  observed for a decode NaN or a partial batch: the only failing model fails at the UNet on
  every image.

- SDXL VAE decode spills 5.5 GB into shared GPU memory at 1024.
  (QA pass 5, D1) With the LLM already unloaded: 162 MB before, 5,541 MB during the 7.6 s
  decode, dedicated peak 11,958 of 12,282 MiB. Step time is not affected. No baseline from
  earlier passes. Related: the VRAM-aware SDXL hires item.

- SD 1.5 hires pass 2 is several times slower than SDXL at the same size.
  (QA pass 4, A6/A7) 1.9-7.1 s/step at 1024 on anything-v5, against 0.36 s/step for SDXL at
  1024. Not explained; the QA guess (the static 64x64 UNet export run at 128x128) is
  unconfirmed.
  The same pass takes 1.9 s/step in latent mode and 7 s/step in pixel mode (same UNet,
  same size), so the pixel route's VAE encode at 1024 probably leaves the UNet short of
  VRAM. For the 1.9 s itself, a likely reason, not measured: the SD 1.5 UNet has
  self-attention at full latent resolution (16384 tokens at 128x128), SDXL has none there.
  QA pass 6: pass 2 saturates dedicated VRAM (about 11.9 of 12 GB) and spills 6-10 GB into
  shared GPU memory in every SD 1.5 x2 run, latent mode included (2.1 s/step).

- VRAM-aware SDXL hires: warn/limit instead of OOM-mid-run.
  SDXL hires at 1.5× (1536px) OOMs the VAE decode on a ~12 GB card — in-app the UNet session's
  CUDA arena stays resident, leaving no room for the mid-block self-attention buffer (O(N²),
  ~2.7 GB at 1536px). Today the user gets a clear "out of GPU memory" error only *after* sitting
  through the (slow, high-res) hires denoise. Improve the UX: surface the VRAM limitation in the
  SettingsPanel hires controls (e.g. a note that high scales need lots of VRAM, or a soft cap
  derived from detected VRAM), so the failure is explained up front rather than discovered
  mid-run. The heavier structural fix — tiled VAE decode (`VaeDecodeStrategy` stub in `SdVae.cpp`)
  so large decodes never allocate one giant attention buffer — would remove the ceiling entirely;
  pair it with the arena-shrinkage option (release the UNet arena before decode) if pursued.
  Related: the "split cached model state from per-run mutable state" high-priority item.

- The initial LLM model load cannot be interrupted.
  (`ImageGeneratorController`, `OrtLlmEnhancer`) `OgaModel::Create` has no cancel hook, so
  closing the app while the LLM is still loading waits for the load to finish. Enhancement
  itself stops within one token; there is no user-facing "cancel enhance" button yet (the stop
  token is in place for one).

- Enhance makes an already enhanced prompt longer every time.
  (QA pass 8, C2) With nothing typed in between: 396 -> 679 -> 803 characters, 1198 after
  two more; far past CLIP's 77 tokens. The model adds clauses to its own text. The words
  typed by hand that are put back after the answer add to it when the model has reworded
  them ("wearing a red cape" next to its "deep crimson cape"); they also end up in a
  different order than typed. Idea, not tried with the real LLM: on a text that is the
  previous answer plus additions, instruct the model to work the additions in without
  lengthening. Related: the "strong" mode item below.

- Prompt enhancement always runs in "strong" mode.
  (`ImageGeneratorController`, `kEnhanceStrength` = 1.0) It no longer follows the img2img
  strength slider. A moderate default (0.5), or a setting, is still open: that wording has
  never been run through the real LLM.

- Responsive layout for small windows.
  The settings rail is a fixed ~450 px, so at a 760 px wide window the result panel is squeezed
  to under 300 px. Scale the rail (or collapse it) below a width threshold.

- Numeric fields still edit by hand.
  The seed and LoRA-strength fields in `SettingsPanel` keep their own editing code (digits
  only, no selection range, no undo). Low value; move them onto `TextEditBuffer` with an
  input filter only if they need more.

- Four side findings of QA pass 9: decided 2026-12-03, not implemented.
  (`shared_vm/qa-report-9/report.md`, "Unexpected" 3 to 6.) Nothing below is written yet.
  - Enhance keeps old negatives on a new prompt. The model's negative is merged into the
    field, never replacing it (`PromptMerge::mergeRewrite`), so negatives of earlier,
    unrelated prompts stay. Decided: when the positive is a new prompt (the launch text
    no longer holds the previous rewrite's subject), the negatives added by earlier
    Enhances are removed before the new answer's are merged; hand-typed ones stay; the
    same prompt enhanced again still adds up. Needs the list of model-added negatives
    since the last new prompt: passed to and returned by `llm::applyEnhancement`, kept
    by the controller next to `enhanceLastRewrite_`. Accepted: a new prompt whose answer
    has no negative leaves only the hand-typed ones (possibly none); a typed negative
    identical to one of the model's goes with them.
  - The model's negative sometimes describes the subject ("a poorly made bowl of ramen,
    with a sad, congealed mess of noodles"), which puts the subject in the negative.
    Decided, both: (1) system prompt (`OrtLlmEnhancer.cpp`, NEGATIVE PROMPT RULES): short
    defect tags of one to three words, no sentences, never the subject, always a
    `negative_prompt`; (2) filter in `applyEnhancement` before the merge: a model
    negative token is dropped when it has more than 4 words or contains a word of the
    typed subject (the text before the first comma, small words ignored), and the drop
    is logged. The user's own negatives are never filtered. The filter only reduces the
    problem (the ramen answer keeps "congealed mess of noodles").
  - The chip row pushes the Negative field down. No height is reserved
    (`SettingsPanel.cpp`, `chipsBlockH`): the field and the cards under it move 28 px
    when the first chips appear and 22 px more when they wrap to a second row; on SD 1.5
    the compiled preview line adds 18 px with the first text. QA's click aimed at
    Negative missed because of that. Decided: always reserve one chip row; the second-row
    jump stays. Proposed with it, not ruled on: reserve the preview line whenever an
    SD 1.5 model is selected, or the fix is only complete on SDXL.
  - `export.log` is appended across imports (`ModelImporter.cpp`, `std::ios::app`), so a
    failed import can send the user to an older run's error. Decided: keep appending
    (a resume needs the first half) and start each run with a dated line:
    `===== import <date time> | <checkpoint file> | full / resume =====`.
  To verify once done: build and domain tests for the merge and the filter; the new
  system prompt with the real LLM, the layout by eye and the separator on a real import
  need the Windows build.

- An import needs 13.6 GB of memory for SD 1.5 and 22.9 GB for SDXL.
  (QA passes 9 and 10) Peak private memory of the Python process on Windows: 11.6 to
  13.9 GB over five SD 1.5 imports (working set 7.2 GB), 22.9 GB for
  `dreamshaperXL_lightningDPMSDE` (working set 11.6 GB, reached about 35 s into the
  import). Most of it is paged, so the import passed on the QA machine; with less RAM
  and a small page file an SDXL import may fail. Not investigated: which step holds the
  peak. The whole pipeline is loaded before the first component is exported (see the
  15 GB text-encoder re-export above).

## Low Priority

- Wheel direction over the settings rail looked inverted to the QA tool.
  (QA Dec 2026) The code uses the same sign as the gallery, so this is probably the tool; check
  by hand.

- Not verified yet.
  The pinned import packages: QA pass 6 ran `pip install -r` on the machine the pins were
  read from and nothing changed, as expected. No venv has been built from the pinned file
  from scratch, and wheels for Python 3.10 / 3.11 are unchecked.
  The wrapped failure reason and log path of the import dialog, and the short certificate
  message: pass 6 produced no failure long enough to wrap and no certificate error.
  The goldens were re-captured on 2026-12-03 from the Linux CUDA build under WSL2
  (`perfectdeliberate_v5SD15` and `juggernautXL_ragnarokBy`, each with a LoRA combo, see
  `docs/90_debug/golden_harness.md`). `golden_harness.sh hires-repro` cannot pass on the SDXL
  model with 12 GB: the hires pass at scale 1.5 (1536x1536, pixel mode) runs out of GPU
  memory in the VAE encoder (`/encoder/mid_block/attentions.0/Softmax`, a 2.7 GB buffer).
  `cancel-restore` passes there only because its first pass ends on that same error; it
  does not test a cancel on SDXL. The harness has no SDXL hires coverage until its hires
  combos use a size that fits (a lower scale, or latent mode).
  Not checked: whether
  the Windows build gives the same bytes, and the GUI exit path of the model release
  added to `main()` (only the headless path was run).
  Enhance accepting an answer with extra JSON keys, and cutting a `negative_prompt:`
  label out of the prompt string: covered by the domain tests, not seen with the real
  LLM (QA pass 8 did not get such an answer again after the first fix).
  Everything else that was listed here was confirmed by QA pass 6 (build `bb6332f`,
  `shared_vm/qa-report-6/report.md`).

- Findings of QA pass 6, none investigated unless said.
  - Import dialog: after a cancel and a resume the final elapsed time was 6:38 for a run
    of 8:39 (C3). Seen once: QA pass 7 repeated it and got 8:46 for 8:46 (the values in
    between could not be read). The clock is started in one place
    (`ModelImporter::start`) and nothing found restarts it.
  - Import dialog: the status line under the steps shows raw Python tracer text
    (`if dim % default_overall_up_factor != 0:`).
  - Import dialog: the Arch field keeps the previous file's detected value until Import
    is clicked on the new file (C5).
  - `python_env_setup.log` says `Creating virtual environment` on every import; the
    line in `PythonEnvManager.cpp` is logged whether or not the venv exists.
  - A re-import sets `capabilities.verified` to false where the old `model.json` said
    true. Expected: the UNet forward is skipped (see the fp16 UNet item), and the old
    value predates that honesty.
  - About 2 SDXL runs in 7 are 15 % slower (425 ms/step against 370), with no trend over
    Enhance -> Generate cycles. Not explained.
  - An SDXL generation leaves about 6.4 GB of shared GPU memory in use after the image
    is done; it is released when Enhance unloads the model.
  - The app opens a console window (the Windows build is a console program: plain
    `add_executable` in `CMakeLists.txt`). During an import it comes to the front and
    covers the app (QA pass 7). It also fills with `Failed to load font /usr/share/fonts/...`
    lines: `Theme.cpp` and `Screen.cpp` try the Linux font paths first on every platform.
    Proposed, not done: release the console at startup when the app owns it alone
    (started from a shortcut) and keep it when started from a terminal, since headless
    runs print there; try the platform's own font paths first.
  - Possible blocky patches in the SD 1.5 `goblin_v0.1a` LoRA image (D3,
    `qa-report-6/img/d3_goblin_lora_seed42.png`); QA was unsure, not looked at.

- Small findings of QA pass 4, none investigated.
  - `import_source.json` stores a negative `mtime` (`-4662690312`); it is stable, so
    comparisons still work.
  - The LoRA strength field has no Ctrl+A (see "Numeric fields still edit by hand").
  - At the restored window size the Seed field is partly hidden behind Generate (see
    "Responsive layout for small windows").
  - LoRAs with 3x3 convolution layers (LoCon) are not supported: their base weights are
    not exported and the resnet block names are not translated.
  - Not a defect: an SD 1.5 LoRA patches 66 of its 72 text-encoder layers. The text
    encoder is exported with clip-skip 2 (`export_onnx_models.py`, penultimate hidden
    state), so encoder layer 11 is not in `text_encoder.onnx` and its 6 LoRA layers have
    nothing to patch (checked on anything-v5 with `goblin_v0.1a`). They could not change
    the output.
  - The import dialog reported "0:06 elapsed" after a 9-minute import. No cause found in the
    code (9:06 would be correct); ask for a screenshot next pass.
  - The app once took more than 3 s to exit after a long GUI session.

- Non-blocking import file picker with a typed-path fallback.
  The picker blocks the render loop, and without zenity (Linux) there is no way to enter a path.

- Non-ASCII paths in `Subprocess` on Windows.
  (plausible) The ANSI APIs probably fail on non-ASCII paths (accented user name or model
  file name). Move to the wide-char APIs; needs Windows to test.

- Clean local/project hygiene entries.
  The repo has an untracked `.codex` file, an empty `src/services` directory, and an unignored
  empty `cache_dir`. Decide whether `cache_dir` and `src/services` are intentional, then remove
  or ignore/document them.

- Replace `BrowseTarget` enum with a string-keyed map.
  (`ImageGeneratorController.hpp`) Each new configurable path requires a new enum value, a new
  switch case in `update()`, and a new entry in `openSettings()`. A map of browse targets and
  their descriptions removes all three edits.

- Replace `GLOB_RECURSE` in CMake with explicit file lists (or document the tradeoff).
  (`CMakeLists.txt`) Any `.cpp` dropped in `src/` compiles automatically, including accidental
  debug files. Either switch to explicit lists or add a comment so future contributors know the
  current approach is intentional.

- Replace timestamp-only preset IDs with an ID provider.
  `PresetManager` generates IDs from millisecond timestamps (`generateId()`). Introduce a small
  `IdGenerator` abstraction so IDs are collision-resistant and tests can inject deterministic IDs.

- Evaluate FLUX.2 klein 4B support (undecided — spike first).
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
