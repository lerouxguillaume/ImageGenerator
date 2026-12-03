# LLM Prompt Enhancement

Optional system using ORT GenAI.

---

# Architecture

- `IPromptEnhancer` interface (`src/llm/IPromptEnhancer.hpp`)
- `OrtLlmEnhancer` implementation
- `NullPromptEnhancer` fallback (no-op, always returns original)

---

# Mode

Stateless transform operating on raw strings:

```
LLMRequest { prompt, instruction, model, strength }
    → IPromptEnhancer::transform()
    → LLMResponse { prompt, negative_prompt }
```

---

# Integration with Prompt DSL (Phase 7 Step 2)

The controller does **not** replace the user's text with LLM output directly.
Instead it applies the result through the DSL (`PromptMerge::mergeRewrite`, see
docs/85_prompt/prompt_dsl.md):

```
text at launch → parse → launch DSL
text now       → parse → current DSL
LLM output     → parse → rewrite DSL
mergeRewrite(launch, current, rewrite) → compile(SDXL) → back to the two fields
```

The positive answer is a rewrite of the text the model was given, so it replaces that
text; what the user typed into the field while the model ran, or since the previous
answer, is kept after it when the answer leaves it out. The negative answer is merged
into the current negative. The launch text is kept in
`ImageGeneratorController::enhanceLaunchPositive_`, the previous answer in
`enhanceLastRewrite_`, the negatives added by answers since the last new prompt in
`enhanceModelNegatives_` (removed when Enhance runs on a new prompt, see
docs/60_llm/prompt_transform.md).

---

# VRAM: the LLM is unloaded for a generation

The enhancer keeps about 3.2 GB of VRAM. SDXL alone peaks at 11.9 GB of a 12 GB card, so
with both loaded the UNet spilled into shared memory: 7.0 s/step against 0.37 (QA pass 4).

- The model is loaded at startup when `promptEnhancer.modelDir` is set, as before.
- `launchGeneration()` calls `parkLlm()`: the enhancer is dropped (`llmParked_ = true`) and
  its VRAM is released when the last reference goes. An enhancement still running is
  stopped through its stop token (it returns within one token) and its answer is dropped,
  not merged: left to finish, it kept the LLM next to SDXL for 30 s at 1.5 s/step (QA
  pass 5).
- While parked the Enhance bar stays offered. The next Enhance reloads the model (the bar
  shows "LLM loading...", a few seconds) and then runs the enhancement.
- While a generation is running Enhance is disabled (`LlmBar::generationBusy`). A load that
  finishes during a run is discarded.
- The reverse holds too: the Enhance that reloads a parked LLM first frees the cached image
  model (`PortraitGeneratorAi::releaseLoadedModel()` → `ModelManager::clear()`), so the two
  are never resident together. Loaded next to an SDXL model, the LLM spilled into shared
  GPU memory and an Enhance took 11-32 s against about 1 s (QA pass 5). The cost is a model
  reload on the next Generate (about 19 s for SDXL). It is only done when no generation
  thread is alive.

---

# Producing the model

The runtime consumes an **ort-genai** model directory (`model.onnx` +
`genai_config.json` + tokenizer files), pointed at by
`config.json → promptEnhancer.modelDir`. `scripts/export_llm_onnx.py` is the
**only** producer of that directory — it wraps the ort-genai model builder and
patches `tokenizer_config.json` so `OgaTokenizer` accepts it. It is a standalone,
manually-run tool (never invoked by the app or the import pipeline):

```bash
# CPU int4 (smallest, recommended for prompt enhancement)
python scripts/export_llm_onnx.py <hf_model_id_or_local_path> --output models/my-llm-onnx
```

"Uncensored" behaviour, if wanted, comes entirely from the chosen HuggingFace
weights — no safety layer is added or removed by the script. See the script's
docstring for the DirectML/CUDA and precision variants.

---

# Rules

- Do NOT add an `enhance()` method to `IPromptEnhancer` — `transform()` is the only mode
- Empty `instruction` signals generic improvement and is handled internally
- LLM output is treated as a DSL patch, never as a full prompt replacement
