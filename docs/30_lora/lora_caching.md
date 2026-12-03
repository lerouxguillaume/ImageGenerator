# LoRA Caching

What a `LoraInjector` keeps, and for how long.

---

# 1. ONNX metadata (kept)

Per ONNX model file, for the life of the injector:
- external initializer index (names, shapes, dtypes)
- suffix map used to match LoRA keys

Injectors live in the static `s_injectors` map (`SdLoader.cpp`), keyed by `.onnx` path.
When a model is loaded with LoRAs, the injectors of every other model are erased
(`ModelManager` keeps a single model resident).

---

# 2. Base weights and merged tensors (one load only)

`applyLoras()` reads the companion `<stem>_weights.safetensors` (upcast to fp32), computes
`W_base + Σ scale · delta` for the layers the adapters patch, and stores the result under a
key made of model path, LoRA set and scales.

Both are **released as soon as the sessions that need them are built**
(`LoraInjector::releaseWeights()`, called by `loadModels()` after each component, and again
on scope exit so a failed session load frees them too):

- the base weights of an SDXL model are about 12 GB once in fp32 (UNet 4.5 GB as fp16 on
  disk, text encoder 2 2.8 GB, text encoder 0.5 GB); they used to stay in memory for the
  life of the process, for every model ever used with a LoRA
- the merged-tensor cache holds one entry and exists for the second session of the same
  load (the CPU-fallback UNet on non-CUDA builds): `ModelManager` already keeps the loaded
  sessions, so the same LoRA set is never asked for twice otherwise

Cost: every change of LoRA set or strength reads the companion files again. It is added
to a session reload that takes far longer.

---

# Rules

- Do NOT create local `LoraInjector` instances inside `loadModels()` — always use references from the static `s_injectors` map so the ONNX metadata is parsed once per model
- Do NOT keep base weights or merged tensors past a load — `releaseWeights()` after the last session that uses the injector
- Do NOT call `AddExternalInitializers` on the shared `unetOpts`/`auxOpts` — always `Clone()` first; mutating shared opts corrupts all subsequent sessions
- Do NOT destroy `LoraOverrides` before `Ort::Session` constructor returns — `Ort::Value` views inside it point into `LoraOverrides` backing buffers
