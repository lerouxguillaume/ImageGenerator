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