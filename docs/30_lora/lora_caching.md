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

`applyLoras()` reads the companion `<stem>_weights.safetensors` (upcast to fp32; a
convolution weight that is not in it is read from `<stem>.onnx.data` when a layer asks for
it, see lora_matching.md), computes
`W_base + Σ scale · delta` for the layers the adapters patch, and stores the result under a
key made of model path, LoRA set and scales.

The base weights are **released as soon as the merge is computed**, before the session is
built: the merge moves each weight it patches into its accumulator instead of copying it.
The merged tensors are **released as soon as the sessions that need them are built**
(`LoraInjector::releaseWeights()`, called by `loadModels()` after each component, and again
on scope exit so a failed session load frees them too). They exist once: the `Ort::Value`s
of a `LoraOverrides` point into the cached buffers, which it co-owns. While an SDXL UNet
session is built the injector holds about 4.5 GB. Until 2026-12-03 it held about 18 GB
there (fp32 base weights, merged tensors and a copy of them for the overrides); the dev box
(19 GiB) froze at that step that day, cause not confirmed.

- the base weights of an SDXL model are about 12 GB once in fp32 (UNet 4.5 GB as fp16 on
  disk, text encoder 2 2.8 GB, text encoder 0.5 GB); they used to stay in memory for the
  life of the process, for every model ever used with a LoRA
- the merged-tensor cache holds one entry and exists for the second session of the same
  load (the CPU-fallback UNet on non-CUDA builds): `ModelManager` already keeps the loaded
  sessions, so the same LoRA set is never asked for twice otherwise

Cost: every change of LoRA set or strength reads the companion files again. It is added
to a session reload that takes far longer.

The merge (`computeLoraDelta`), the fp16 upcast of a weight read from the data file, the
NaN check and the conversion back to fp16 are shared between the CPU threads
(`parallelFor`, `src/portraits/sd/ParallelFor.hpp`); each output row or element is still
computed by one thread in the same order, so the result is the same bytes as a single
loop. A LoCon's convolutions are the heavy case: about 8 s for the SD 1.5 UNet with a
rank-30 LoCon on the dev box (29 s on one thread).

---

# Rules

- Do NOT create local `LoraInjector` instances inside `loadModels()` — always use references from the static `s_injectors` map so the ONNX metadata is parsed once per model
- Do NOT keep base weights or merged tensors past a load — `releaseWeights()` after the last session that uses the injector
- Do NOT call `AddExternalInitializers` on the shared `unetOpts`/`auxOpts` — always `Clone()` first; mutating shared opts corrupts all subsequent sessions
- Do NOT destroy `LoraOverrides` before `Ort::Session` constructor returns — the `Ort::Value` views inside it point into the merged tensors it co-owns
- Do NOT copy the merged tensors or keep the base weights while a session is built — on SDXL each is several GB
