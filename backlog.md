# Technical Debt Backlog

## High Priority

- Enhance is unreliable with the real LLM (QA pass 12, section A, build `0ca1c08`).
  (`shared_vm/qa-report-12/report.md`; docs/60_llm/prompt_transform.md) Four things, seen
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
  In Pixel mode at 1.5× the failure is in the VAE *encoder* (QA pass 12, H6:
  `/encoder/mid_block/attentions.0/Softmax`, a 2.7 GB request, about 19 s after the first
  pass and before any second-pass step), so tiling has to cover the encode as well. The app
  survives it: the error text is the expected one, and generating, changing model, Enhance
  and closing all work afterwards (twice).

- LoCon LoRAs (convolution layers): supported since 2026-12-03, partly verified.
  (docs/30_lora/lora_matching.md, lora_key_format.md) Convolution base weights are read
  from the model's own data file, so no re-import is needed. Checked with one file,
  `Warrior_Couture.safetensors` (SD 1.5, LyCORIS three-part convolutions), on the Linux
  CUDA build and on Windows (QA pass 12, F1): 278 of 278 UNet layers applied, 64 base
  weights read, clean image. Not checked:
  - the values against a reference implementation (PyTorch run with the same file); the
    three-part formula is only tested against the sum written out;
  - a LoCon in the plain form (kernel in `down`), and any SDXL LoCon: no such file yet;
    the translation of the LDM resnet / sampler names has run in the domain tests only.
  LoHa and LoKr are not applied; the log names them.
  Memory while a LoRA is merged (docs/30_lora/lora_caching.md): the base weights are
  freed before the session is built and the merged tensors are not copied. The SDXL LoRA
  run peaks at 9.5 GB for the app on Linux and at 9.3 GB of working set on Windows (QA
  pass 12, F3: 722 of 722, three `base weights released` lines). Not explained: the app
  stays at about 9.3 GB once the merged tensors are released; on Windows the same run
  peaks at 19.4 GB of private bytes and takes 123 s against about 50 s on Linux, 61 s of
  it loading the UNet with the LoRA.

- An import peaks at 13.6 GB of memory for SD 1.5 and 22.9 GB for SDXL, mostly paged (QA passes 9 and 10); not investigated, kept as a note by decision of 2026-12-03.

## Low Priority

- The mouse wheel does not scroll the left panel.
  (QA pass 12, G11, window 1300x560: only dragging the scrollbar works.) Earlier passes
  reported the wheel direction as inverted; the code uses the same sign as the gallery.
  Both may come from the QA tool's injected wheel, so check by hand first.

- Seed and LoRA-strength fields: three details left (QA pass 12, section G; the rest
  passes: typing, paste, Ctrl+A, mouse selection, lock on edit, strength in the log,
  clipping under the Generate strip).
  - Ctrl+Z in the LoRA strength field goes back to the starting value in one step, not
    edit by edit as in the seed field (G9).
  - A seed of `-5` is accepted and a random seed is used and shown, but the switch stays
    "Locked" on that random number, so the next run reuses it (G8).
  - The `auto — random each run` hint of an emptied seed field appears only once another
    text field takes the focus; a click on an empty area or on the image leaves the focus
    in the seed field (G6).

- A model id made from an accented file name is unreadable and can collide.
  (QA pass 12, H1; `import_plan::sanitizeId`) `toonyou_é.safetensors` gives the id and
  folder `toonyou___`: each byte of the UTF-8 character becomes `_`. Two different
  accented names of the same length give the same id. The import itself, the file picker,
  an accented output folder and the gallery all work on Windows.

- Small findings of QA pass 12, not investigated.
  - The import dialog showed "~14:35 left" at 0:17 for an import that took 1:15.
  - Started from PowerShell, the console prints σ, — and → garbled (`¤â`, `Ô Çö`); the
    log file is right.
  - Once, the app started with `Start-Process` was gone about a minute later: no dialog,
    no crash event, log ending at "ready in 5439 ms". Not reproduced.
  - A cancelled re-import leaves `<id>.staging/` on disk until the same file is imported
    again (it is what a resume reuses); nothing removes it otherwise.
  - After an SDXL generation about 5.7 GB of shared GPU memory stays in use next to
    11.9 GB dedicated (I2, as in QA pass 6); both are released when Enhance unloads the
    model (553 MB / 169 MB left). To decide whether anything is done about it.
  - The prompt dump of Enhance goes to the log as lines without a timestamp.

- Not verified yet.
  Import:
  - No venv has been built from the pinned package file from scratch, and wheels for
    Python 3.10 / 3.11 are unchecked.
  - The wrapped failure reason and log path of the import dialog, and the short
    certificate message: no failure long enough to wrap and no certificate error so far.
  - The failure path of `check_external_data_layout` (an import whose weight file is
    damaged must fail) has not run on Windows: nothing was damaged in QA pass 10.
  - A model imported before fingerprints is replaced once by a different file of the
    same name.
  Generation:
  - The SDXL second text encoder's padding (id 0) was compared before / after in the
    app, never with a PyTorch reference (a diffusers SDXL run needs about 14 GB of RAM).
  - Under WSL2 one out-of-memory run in five failed with a raw ONNX Runtime message
    (`Non-zero status code returned while running Conv node ...
    /decoder/up_blocks.3/resnets.0 ...`) instead of "Out of GPU memory": the text was not
    captured, so the wording that should be recognised is not known. On Windows the two
    runs of QA pass 12 gave the expected text.
  - The Windows build is deterministic (same bytes on two runs, and the same as QA pass
    10 for SD 1.5) but does not give the bytes of the Linux CUDA goldens (QA pass 12,
    F4), so the goldens say nothing about Windows.
  Enhance:
  - A `negative_prompt:` label inside the prompt string: covered by the domain tests,
    not seen with the real LLM. (An extra JSON key was seen in QA pass 12, A6, and
    ignored as intended.)

- Small findings of QA pass 4, not investigated.
  - `import_source.json` stores a negative `mtime` (`-4662690312`). Left as is on purpose:
    it is stable, and changing the clock would make every model imported so far look like
    a different file on its next re-import.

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
