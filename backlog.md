# Technical Debt Backlog

## High Priority

- Re-import is staged and swapped: written 2026-12-03, never run end to end.
  (`import_plan`, `ModelImporter.cpp`, docs/55_import/import_pipeline.md) A model that
  exists is now exported to `<id>.staging/` and swapped in when the export is complete,
  after the loaded model is released. Covered by the domain tests: the plan rules and the
  directory swap. Not run at all: an import through the dialog with this code, on Linux
  or Windows. To check on Windows:
  - a re-import that completes: the model is replaced, `<id>.staging` and `<id>.old` are
    gone, and a generation right after uses the new files, also when that model was
    loaded before the re-import;
  - a re-import cancelled during export, and one cancelled during verification (QA pass
    4, E5): the registered model still generates and its `model.json` is whole; the same
    file imported again resumes;
  - a re-import that ends while a generation is running with that model: the swap waits;
  - whether the rename works with the app's files closed but the folder open elsewhere
    (Explorer), and what the dialog says when it fails.
  Still true: a model imported before fingerprints is replaced once by a different file
  of the same name.

## Medium Priority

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
  The same decode already spills at 1024 without hires (QA pass 5, D1: 5.5 GB of shared GPU
  memory during the 7.6 s decode, dedicated peak 11,958 of 12,282 MiB).

- Enhance made an already enhanced prompt longer every time: length rule added, to verify.
  (QA pass 8, C2: 396 -> 679 -> 803 characters with nothing typed in between; CLIP reads
  75 tokens, about 300 characters.) The system prompt now limits the answer to 50 words
  and asks for a rework, not additions, on a prompt that is already detailed
  (docs/60_llm/prompt_transform.md). Not run through the real LLM: check on Windows that
  repeated Enhances stay about the same length, and that the first Enhance of a short
  prompt is not poorer for it. Still true: words typed by hand that the model reworded
  are put back next to its wording ("wearing a red cape" next to "deep crimson cape").

- LoCon LoRAs (convolution layers): supported since 2026-12-03, to verify further.
  (docs/30_lora/lora_matching.md, lora_key_format.md) Convolution base weights are read
  from the model's own data file, so no re-import is needed. Checked on the Linux CUDA
  build with one file, `Warrior_Couture.safetensors` (SD 1.5, LyCORIS three-part
  convolutions): 278 of 278 UNet layers applied (214 before), clean image; the SD 1.5 and
  SDXL goldens, LoRA combos included, are unchanged. Not checked:
  - the values against a reference implementation (PyTorch run with the same file); the
    three-part formula is only tested against the sum written out;
  - a LoCon in the plain form (kernel in `down`), and any SDXL LoCon: no such file yet;
    the translation of the LDM resnet / sampler names has run in the domain tests only;
  - Windows: a generation with `Warrior_Couture` (expected in the log: `278 of 278 UNet
    layer(s) patched` and `64 base weight(s) read from the model's data file`).
  LoHa and LoKr are not applied; the log names them.
  Memory while a LoRA is merged (docs/30_lora/lora_caching.md): the base weights are now
  freed before the session is built and the merged tensors are no longer copied, after the
  dev box froze on the SDXL LoRA golden. That run now peaks at 9.5 GB for the app. Not
  explained: the app stays at about 9.3 GB once the merged tensors are released.

- Four side findings of QA pass 9: done 2026-12-03, to verify on Windows.
  (`shared_vm/qa-report-9/report.md`, "Unexpected" 3 to 6.) Built on Linux, domain tests
  pass; none of it has run in the window or with the real LLM.
  - On a new prompt, Enhance removes the negatives that earlier answers added before
    merging the new ones; hand-typed ones stay (docs/60_llm/prompt_transform.md).
  - The system prompt asks for short defect tags that never name the subject, and a
    model negative of more than 4 words, or sharing a word with the subject, is left out
    and logged. To watch: on an already enhanced prompt the subject is the model's first
    clause, so useful tags can be left out too ("rusty armor" for a knight in armor).
  - One chip row is always reserved, and the compiled preview line whenever an SD 1.5
    model is selected, so the Negative field no longer moves with the first text. A
    wrap to a second chip row still moves it 22 px.
  - `export.log` starts each run with a dated line
    (`===== import <date time> | <checkpoint file> | full / resume =====`).
  To check: the answers of the real LLM with the new system prompt (is there always a
  `negative_prompt`, are they tags), what the log says was left out, the layout by eye,
  the separator on a real import and on a resume.

- An import peaks at 13.6 GB of memory for SD 1.5 and 22.9 GB for SDXL, mostly paged (QA passes 9 and 10); not investigated, kept as a note by decision of 2026-12-03.

## Low Priority

- Wheel direction over the settings rail looked inverted to the QA tool.
  (QA Dec 2026) The code uses the same sign as the gallery, so this is probably the tool; check
  by hand.

- Not verified yet.
  Import:
  - No venv has been built from the pinned package file from scratch, and wheels for
    Python 3.10 / 3.11 are unchecked.
  - The wrapped failure reason and log path of the import dialog, and the short
    certificate message: no failure long enough to wrap and no certificate error so far.
  - The failure path of `check_external_data_layout` (an import whose weight file is
    damaged must fail) has not run on Windows: nothing was damaged in QA pass 10.
  - Done 2026-12-03, not seen in the dialog: the line under the steps skips Python
    warnings (it showed `if dim % default_overall_up_factor != 0:`); the Arch field is
    emptied when another file is picked; `python_env_setup.log` says `Updating` instead
    of `Creating` when the venv exists. Why setup ran on every import of QA pass 6 was
    not looked at (it should be skipped when the venv is ready).
  Generation:
  - Whether the Windows build gives the same bytes as the goldens (Linux CUDA), and the
    GUI exit path of the model release added to `main()` (only the headless path ran).
  - The SDXL second text encoder's padding (id 0) was compared before / after in the
    app, never with a PyTorch reference (a diffusers SDXL run needs about 14 GB of RAM).
  - After an out-of-memory error, freeing the model can end the process with `Unhandled
    exception` (`cudaFreeHost`, thrown inside ONNX Runtime; 5 runs of 5 on the SDXL hires
    run at scale 1.25 under WSL2). At exit this is avoided since 2026-12-03 (the model is
    not released after a GPU error). Not known: whether the app dies the same way in a
    session, when the model is released after such an error (another model selected,
    Enhance unloading it). To try on Windows: provoke the SDXL hires out-of-memory, then
    select another model and generate, Enhance, and close the app.
  - One of those five runs failed with a raw ONNX Runtime message (`Non-zero status code
    returned while running Conv node ... /decoder/up_blocks.3/resnets.0 ...`) instead of
    "Out of GPU memory": the text was not captured, so the wording that should be
    recognised is not known.
  Enhance:
  - An answer with extra JSON keys, and a `negative_prompt:` label inside the prompt
    string: covered by the domain tests, not seen with the real LLM.
  UI:
  - The seed and LoRA-strength fields are `SingleLineTextField`s with a numeric rule since
    2026-12-03 (docs/70_ui/ui_architecture.md). Built on Linux, rules covered by the
    domain tests; never seen in the window. To check: typing, paste of a text with
    digits in it, Ctrl+A, selection by mouse, undo; the seed locks on an edit and unlocks
    when emptied; a strength typed in the LoRA panel is the one the log shows; the seed
    field half scrolled under the Generate strip does not draw over it.
  - The Windows console no longer fills with `Failed to load font /usr/share/fonts/...`
    (candidates are checked before SFML is given them): to confirm on Windows.

- Findings of QA pass 6.
  - To measure again in the QA round, then decide (2026-12-03): about 2 SDXL runs in 7
    were 15 % slower (425 ms/step against 370), with no trend over Enhance -> Generate
    cycles; an SDXL generation left about 6.4 GB of shared GPU memory in use after the
    image was done, released when Enhance unloaded the model.
  - The console window that opened with the app and covered it during an import (QA pass
    7): the app now lets go of a console it owns alone. Compiled only; to check in the QA
    round that no console window stays when the app is started from the Explorer, and
    that a start from PowerShell still prints there.

- Small findings of QA pass 4, not investigated.
  - `import_source.json` stores a negative `mtime` (`-4662690312`). Left as is on purpose:
    it is stable, and changing the clock would make every model imported so far look like
    a different file on its next re-import.

- Non-ASCII paths on Windows: fixed for generation, import not checked.
  A path with an accent failed everywhere (`Cannot convert character sequence`), not only
  in `Subprocess`. The exe now has a manifest that makes UTF-8 the process code page
  (docs/00_overview/build_system.md); a headless generation with an accented model folder
  and output path works on Windows. To check in the QA round: an import of a checkpoint
  whose file name has an accent (the Python child gets the path on its command line and
  the venv lives under the user folder), the file picker, and the settings folders.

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
