# Prompt Transform

Transforms a prompt using a local LLM and merges the result back into the DSL.

---

# Input (`LLMRequest`)

| Field | Type | Notes |
|---|---|---|
| `prompt` | `std::string` | Compiled positive prompt (SDXL form) |
| `instruction` | `std::string` | User instruction; empty = generic improve |
| `model` | `ModelType` | SD15 or SDXL — informs LLM style hints |
| `strength` | `float` | 0.0–1.0 enhancement intensity. The controller always sends `kEnhanceStrength` = 1.0 ("strong"); it is not the img2img strength slider |

---

# Output (`LLMResponse`)

| Field | Type | Notes |
|---|---|---|
| `prompt` | `std::string` | Enhanced positive prompt |
| `negative_prompt` | `std::string` | Generated negative prompt; empty when the model answered with the positive prompt alone, which leaves the user's negative unchanged |
| `ok` | `bool` | `false` = no usable result; the two fields above are then empty |
| `error` | `std::string` | Short user-facing reason when `!ok` |

---

# Behaviour

Uses structured JSON output enforced by prompt engineering.  
Pre-fills the assistant turn with `{` so the model generates valid JSON directly.  
`JsonStreamTracker` detects structural JSON completion and stops generation early.

**Token budget**: `max_length` (which counts prompt + generated tokens) is set to
`inputTokens + kMaxNewTokens` (400). A fixed total left almost no room for the
answer once the system prompt (~600 tokens) and the user's prompt were counted.

**Length.** The system prompt limits the answer to 50 words and tells the model to rework
an already detailed prompt within that length instead of adding clauses: CLIP reads 75
tokens, and an already enhanced prompt grew at every Enhance (QA pass 8: 396, 679, 803
characters), so most of it was ignored. The wording has not been run through the real
LLM. Whatever the source of the text, the pipeline logs a prompt that is cut
(`Prompt is N tokens: CLIP reads 75, the last M are ignored`, `SdTextEncoder.cpp`).

**Failure is reported, never faked.** When the model is unavailable, the answer
is cut off, no valid JSON object is found, or GenAI throws, `transform()` returns
`LLMResponse::failure(reason)`. It does not return the original prompt with a
canned negative: the caller merges whatever it receives, so that used to add
"worst quality, low quality, …" to the user's negative prompt on every failed
enhance. `NullPromptEnhancer` and the no-GenAI stub also return a failure.

---

# Merge flow (controller side)

The controller applies the LLM output through the prompt DSL (`PromptMerge::mergeRewrite`), never by setting the raw answer.

`launchEnhancement` starts `enhancementFuture_` (a `std::future<LLMResponse>` owned by the controller) on the positive text as it is at that moment. The worker captures a `shared_ptr` copy of `enhancer` so swapping the enhancer in settings cannot free the object mid-flight.

`transform()` takes a `std::stop_token`, checked before each generated token; once stop is
requested it returns `LLMResponse::failure("cancelled")`. The controller owns one
`std::stop_source` per run (`enhanceStop_`, declared after the future so it is destroyed
first) and requests stop on destruction, so closing the app mid-enhance waits for one token
rather than the whole generation. There is no deadline: the 400-token cap bounds a run.
Starting a generation also requests stop (`parkLlm()`); `update()` then drops that run's
result without merging it and without an error in the bar.

`update()` polls the future and applies the result through the headless
`llm::applyEnhancement()` (`src/llm/EnhancementApply.{hpp,cpp}`):

```cpp
const LLMResponse result = enhancementFuture_.get();
if (const auto texts = llm::applyEnhancement(enhanceLaunchPositive_,
                                             sp.positiveArea.getText(),
                                             sp.negativeArea.getText(), result,
                                             enhanceLastRewrite_, enhanceModelNegatives_)) {
    enhanceLastRewrite_    = result.prompt;
    enhanceModelNegatives_ = texts->modelNegatives;
    sp.positiveArea.replaceTextUndoable(texts->positive);
    sp.negativeArea.replaceTextUndoable(texts->negative);
} else {
    view.llmBar.lastError = result.error;   // "Enhance failed: …" in the LLM bar
}
```

- **Positive:** the answer is a rewrite of the text the model was given
  (`enhanceLaunchPositive_`), so it replaces that text. Adding it to the text it rewrote
  made the prompt grow on every Enhance (QA pass 5: about 900 characters after four).
  Tokens typed into the field while the model was running (in the field now, not in the
  launch text) are kept, after the answer. So are tokens typed since the previous answer
  (`enhanceLastRewrite_`) when the new answer leaves them out: the model was given them,
  but small models drop them (QA pass 7: "wearing a red cape", "(red cape:1.3)"). A tag
  deleted meanwhile does not come back unless the answer has it; a tag of the previous
  answer that the new one dropped is gone (Ctrl+Z restores the field).
- **Negative:** the model never sees the current negative, so its answer is merged into
  the field as it is when the result arrives; an empty answer leaves it unchanged.
  The negatives that answers added are remembered (`enhanceModelNegatives_`, returned as
  `PromptTexts::modelNegatives`). When Enhance runs on a new prompt (the launch text no
  longer holds the subject of the previous answer, `PromptMerge::continuesRewrite`), they
  are removed from the field before the new answer's are merged: they described another
  picture (QA pass 9). Negatives typed by hand stay, including one the model also named;
  the same prompt enhanced again keeps adding up. A new prompt whose answer has no
  negative therefore leaves only the hand-typed ones.
  Before the merge, a negative of the answer is left out when it has more than 4 words
  (`llm::kMaxNegativeWords`) or shares a word with the subject of the launch text (the
  text before its first comma; words under 3 letters and a few link words do not count).
  Small models sometimes describe a bad version of the subject ("a poorly made bowl of
  ramen"), which puts the subject in the negative. What is left out is logged
  (`Enhance: negative left out ...`). The system prompt asks for the same thing (short
  defect tags, never the subject); the filter is there because the model does not always
  comply, and it only reduces the problem: "congealed mess of noodles" passes. The
  negatives already in the field are never filtered. On an already enhanced prompt the
  subject is the model's own first clause, which can be long, so more tags share a word
  with it ("rusty armor" for "A knight in silver armor").
- On failure both fields are left untouched and `LlmBar::lastError` shows the
  reason left of the Enhance button until the next attempt.

Negative merge rules: tokens union-deduplicated; patch weight wins on collision.
