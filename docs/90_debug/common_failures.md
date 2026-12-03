# Common Failures

---

# Black image

- bad CFG
- dtype mismatch
- broken scheduler

---

# NaN output

- fp16 overflow
- LoRA corruption
- NaN at step 1, or formless images, on an SD 1.5 model imported on Windows with
  `onnx` 1.21.0 (before the 1.23.2 pin, Dec 2026): a tensor of the weight file lost its last
  byte). Re-import the model — see docs/50_export/export_overview.md
- "The VAE decoder produced an invalid (NaN) image" on an SD1.5 model: the model
  was imported with an fp16 VAE decoder (before Dec 2026). The log shows
  `VAE  input dtype : float16` and `non-finite=<all>/<all>`. Re-import the model
  to get the fp32 decoder — see docs/10_pipeline/dtype_handling.md

---

# No LoRA effect

- suffix mismatch
- missing external index

---

# ONNX crash

- invalid graph export
- missing initializer binding
---

# Out of GPU memory

A run that overflows the card fails with "Out of GPU memory. ..." (`runPipeline()`
recognises the ONNX Runtime messages `Failed to allocate`, `out of memory`,
`CUDA failure 2`, `ALLOC_FAILED`). The model stays cached and the next run works.

One wording is not recognised. Under WSL2, one SDXL hires run in five failed with the raw
message instead (`Non-zero status code returned while running Conv node ...
/decoder/up_blocks.3/resnets.0 ...`); the rest of the text was not kept, so it is not in
the list. Not seen on Windows (QA pass 12: the expected text twice). If a raw message
like this one shows up after a large decode, add its distinctive part to the list in
`runPipeline()`.

Freeing the model after such an error is another matter: ONNX Runtime can throw from
inside its own destructors (`CUDA failure 2: out of memory ... cudaFreeHost`), which no
`catch` in the app can stop, and the process ends on `Unhandled exception`. Seen on
every SDXL hires run at scale 1.25 with 12 GB under WSL2 (the final VAE decode fails).
So after any failed inference call (`sd::inferenceFailureSeen()`), `main()` does not
release the model at exit: it logs `Exit after a GPU error` and leaves with `_Exit`.
A release in the middle of a session (another model selected, Enhance unloading the
model) did not end the app on Windows: QA pass 12 provoked the error twice, then generated
with another model, enhanced and closed without a crash. Not tried under WSL2.
