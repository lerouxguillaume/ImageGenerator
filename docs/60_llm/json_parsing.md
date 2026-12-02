# JSON Parsing

LLM output parsing is robust against malformed output.

---

# Strategy

1. parse full output
2. fallback substring extraction
3. final optional failure fallback

---

# Goal

Never crash pipeline due to malformed LLM output.

---

# Accepted answer

`validateSchema()` in `OrtLlmEnhancer.cpp` accepts the first JSON object in the output that has:

- `"prompt"`: a non-empty string (required)
- `"negative_prompt"`: a string (optional, may be empty)
- no other keys

An answer without `negative_prompt` is a success: the positive prompt is merged and the user's negative prompt is left as it was. Small models (llama32-onnx) return the positive prompt alone on about half of the requests.

Anything else is a failure (`LLMResponse::failure`), never a made-up answer.
