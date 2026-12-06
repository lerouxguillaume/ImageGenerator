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
`CUDA failure 2`, `ALLOC_FAILED`). The model is then released (`Out of GPU memory: the
loaded model is released, the next run loads it again` in the log), and the next run
loads it again on an empty card: 15 s, about 35 s for SDXL with a LoRA.

Why it is released: a session keeps what it took, so after the failed run the card
stayed full. On Windows, after two SDXL hires runs that ran out of memory, every run
then failed in its first second with `CUBLAS failure 1: CUBLAS_STATUS_NOT_INITIALIZED`,
the card at 12.0 of 12.0 GB, until the app was restarted (QA pass 17). Each generation
runs on a new thread, and ONNX Runtime very likely opens its cuBLAS and cuDNN handles
per thread, with no memory left for them (not confirmed in its source). A message with
`STATUS_NOT_INITIALIZED` releases the model too and is given as "The graphics card is
full and the run could not start. Close the app and start it again; ..." in place of
ONNX Runtime's raw text. The release was not seen on a card yet (`qa.md`).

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
