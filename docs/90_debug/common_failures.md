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