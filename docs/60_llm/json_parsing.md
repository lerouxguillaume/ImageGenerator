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

`llm::parseAnswer()` (`src/llm/LlmAnswer.{hpp,cpp}`, headless, covered by the domain tests) accepts the first JSON object in the output that has:

- `"prompt"`: a non-empty string (required)
- `"negative_prompt"`: a string (optional, may be empty)

A `negative_prompt:` (or `negative prompt:`) label inside the `prompt` string ends the prompt there: the model sometimes writes its negative prompt into the positive one, and it was pasted into the Positive field (QA pass 8). What follows the label is used as the negative when the answer has none of its own.

Any other key is ignored. Small models sometimes add `style`, `lighting`, ... next to a good prompt; refusing those answers made Enhance fail on the same input every time (QA pass 7).

An answer without `negative_prompt` is a success: the positive prompt is merged and the user's negative prompt is left as it was. Small models (llama32-onnx) return the positive prompt alone on about half of the requests.

Anything else is a failure (`LLMResponse::failure`), never a made-up answer.
