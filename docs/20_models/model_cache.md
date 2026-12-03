# Model Cache

Managed by `ModelManager`.

---

# Key concept

Models are cached by:

- ModelCacheKey

Includes:
- model path
- LoRA set
- scale values

---

# Behavior

- cache hit → reuse sessions
- cache miss → loadModel()

---

# Residency (bounded to one model)

The cache keeps only the **most recently used** `ModelInstance` resident:

- cache miss → evict the previous model **before** loading the new one, so peak
  GPU memory never holds two models at once
- cache hit → drop any other resident entry, keep the requested one

Rationale: sessions are not free — a full SD1.5 or SDXL model is text_encoder +
unet + vae_decoder (+ vae_encoder) of ORT sessions on the GPU. Letting the cache
grow unbounded across model switches overflows a 12 GB card; Windows then pages
the resident sessions into shared GPU memory and **every** step (even after
switching back) crawls (~4 s vs ~85 ms observed). The cost of the bound is a
reload (~10–15 s) when returning to a previously used model — far cheaper than
the VRAM spill. Note a LoRA change is a distinct key, so toggling LoRA reloads.

`ModelManager::clear()` (reached through `sd::releaseLoadedModels()` /
`PortraitGeneratorAi::releaseLoadedModel()`) drops the resident model on request. The
controller calls it before reloading the LLM for an Enhance, so the image model and the LLM
never share the card (docs/60_llm/llm_overview.md). It must not be called while a
generation is running: `get()` hands out a reference into the cache. `runPipeline()`
holds a process-wide mutex for its whole duration and the release takes the same one, so
a call made during a run now waits for it instead of freeing the model under it.

`sd::withLoadedModelsReleased(action)` (`PortraitGeneratorAi::withLoadedModelReleased`)
takes that mutex, clears the cache and the LoRA injectors, runs `action`, and only then
lets the next run start. The import uses it to replace a model's directory at the end of
a re-import (docs/55_import/import_pipeline.md): the cache key is the directory, not the
files' content, so nothing else would notice that the model changed.

---

# Design goal

Avoid:
- repeated ONNX initialization
- repeated weight loading
- redundant GPU setup

---

# Scale key tolerance

`scaleKey()` = `lround(scale * 1000)`. Two LoRA scales within ±0.0005 map to the same cache key and are treated as identical.

---

# Rules

- Do NOT use `operator[]` to insert into the cache — `GenerationContext` contains non-copyable ORT sessions; use `emplace` with `std::move`