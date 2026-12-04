# Prompt DSL System

Model-agnostic structured prompt representation with model-specific compilation.

---

# Principles

1. DSL is model-agnostic — no model logic inside the structs
2. Compiler is a pure renderer — ordering, formatting, joining only
3. Semantic content (quality boosters) lives in config, not compiler logic
4. Token.value contains raw semantic text only — never embedded A1111 syntax
5. Subject is a normal Token placed first — no special wrapping or weighting
6. Deterministic: same DSL → same compiled string

---

# Data structures (`src/prompt/Prompt.hpp`)

```cpp
struct Token {
    std::string value;      // raw semantic text only — no "(text:1.2)" embedded
    float       weight = 1.0f;
};

struct Prompt {
    std::optional<Token> subject;  // first comma-token (ordering hint only)
    std::vector<Token>   positive; // remaining positive tokens
    std::vector<Token>   negative; // negative tokens
};
```

`subject` is an `optional<Token>` — it carries a clean value and weight, exactly
like any other positive token. It is placed first in the compiled output.

`Prompt` also has `blocks`, empty for a classic prompt: see "Prompt in blocks" below.

---

# Parser (`src/prompt/PromptParser.hpp/cpp`)

```cpp
Prompt PromptParser::parse(const std::string& positiveRaw,
                            const std::string& negativeRaw = {});
```

## Rules

- Split by `,`, trim whitespace, skip empty segments
- First positive segment → `subject` via A1111 weight parsing
- Remaining segments → `positive` tokens via A1111 weight parsing
- Negative segments → `negative` tokens via A1111 weight parsing

All segments go through the same `parseToken()` path — no special-casing.

## A1111 weight parsing

| Input | Token result |
|---|---|
| `(text:1.3)` | `{text, 1.3f}` |
| `(text)` | `{text, 1.1f}` (A1111 bare-parens convention) |
| `text` | `{text, 1.0f}` |
| `(text:nan)` / `(text:inf)` | `{text, 1.0f}` — a non-finite weight is dropped |
| `(text:99)` / `(text:-5)` | weight clamped to `[0, kMaxTokenWeight]` (2.0) |
| `(text:abc)` | `{"text:abc", 1.1f}` — not a number, so the colon is prompt text |

The inside of a `(...)` group is split by **one** function,
`PromptParser::splitGroupWeight()`. The pipeline's own prompt scanner
(`SdTextEncoder.cpp::parseWeightedPrompt`, which receives the compiled string, or
the raw `--prompt` in `--headless-generate`) calls the same function, so the GUI
and headless paths cannot disagree on what a weight is. The text encoder always
tokenizes the stripped text, including for groups whose weight is 1.0.

A1111 syntax is **always stripped** from `value` — weight is extracted into the `weight` field.
No raw `(text:1.2)` strings are stored inside any Token.

## Roundtrip invariant

```
compile(parse(x)) ≈ x
```

Tokens with `weight == 1.0` round-trip exactly; weighted tokens reformat as `(value:weight)`.

---

# Compiler (`src/prompt/PromptCompiler.hpp/cpp`)

```cpp
std::string PromptCompiler::compile(const Prompt& p, ModelType model);
std::string PromptCompiler::compileNegative(const Prompt& p);
```

## Responsibilities (strictly limited)

1. Order tokens: subject → positive
2. Format each token: `value` if weight≈1.0, else `(value:%.2f)`
3. Join with `, `

The compiler does **not** add, remove, or modify semantic content.

## Positive output order

```
1. subject (if set)
2. positive tokens
```

## Model differences

SDXL and SD1.5 are compiled identically. Differences are limited to formatting style;
neither model adds tokens or quality boosters inside the compiler.

If model-specific tokens are needed, add them to `ModelDefaults.qualityBoosters` in
`config.json` — they are injected as normal DSL tokens at generation time, not
by the compiler.

## Token formatting

```
weight ≈ 1.0  →  value
weight ≠ 1.0  →  (value:1.3)      two decimals at most, trailing zero dropped
```

## Logging

Every `compile()` call emits:

```
[PromptCompiler] model=SD15 output="girl, cinematic lighting, (85mm:1.3)"
```

---

# Quality boosters (`AppConfig` / `ModelDefaults`)

Quality boosters are **not** compiler logic. They live in `config.json`:

```json
"modelConfigs": {
  "anything_v5": {
    "qualityBoosters": ["masterpiece", "best quality"]
  }
}
```

At generation time, `ImageGeneratorController::launchGeneration` reads
`ModelDefaults.qualityBoosters` and appends any missing values as normal
`Token{booster, 1.0f}` entries into the DSL before compiling. Duplicates
(already present in user's positive tokens) are skipped.

This keeps boosters as config data and the compiler as a pure renderer.

---

# Merge (`src/prompt/PromptMerge.hpp/cpp`)

```cpp
Prompt PromptMerge::merge(const Prompt& base, const Prompt& patch);
```

Union of two prompts. LLM enhancement uses it for the negative list, through
`mergeRewrite()` below.

## Rules

| Field | Behaviour |
|---|---|
| `subject` | patch overrides if set |
| `positive` | deduplicated by value; patch weight overrides on collision |
| `negative` | same as positive |

## Rewrite (`mergeRewrite`)

```cpp
Prompt PromptMerge::mergeRewrite(const Prompt& launch, const Prompt& current, const Prompt& rewrite,
                                 const Prompt* previousRewrite = nullptr);
```

Applies an LLM enhancement. The enhancer is given the positive text (`launch`) and answers
with a new version of it, so the answer is not a patch: a union kept the old wording next to
the new one and the prompt grew on every Enhance.

| Field | Behaviour |
|---|---|
| `subject` + `positive` | taken from `rewrite`; tokens of `current` that the user typed and the rewrite left out are appended (see below) |
| `negative` | `merge()` of `current` and `rewrite` (the enhancer never sees the current negative) |

- "Typed by the user" means: in `current` and not in `launch` (typed while the model ran),
  or, when `previousRewrite` is given, in `launch` and not in `previousRewrite` (typed since
  the last enhancement). The second rule only applies while `launch` still holds the
  subject of `previousRewrite`; otherwise the text is a new prompt and is replaced whole.
- An unweighted typed token whose words appear in the rewrite (whole words) is not
  repeated. A weighted one is never lost: it is appended, or gives its weight to the
  rewrite's identical token.
- Tokens are compared without case and without a final period.
- `PromptMerge::continuesRewrite(launch, previousRewrite)` is that "still holds the subject"
  test; `llm::applyEnhancement` uses it to drop the negatives of earlier answers on a new
  prompt, before calling `mergeRewrite`.
- Known limit: a sentence of the previous answer that the user edited in place counts as
  typed, so it is kept next to the model's new wording of it.
- A token of the previous answer that the rewrite dropped is gone; a token the user
  deleted meanwhile does not come back.
- When a token is appended after one that ends a sentence, that trailing period is removed
  (no `glade., red cape`).
- A rewrite with no subject falls back to `merge(current, rewrite)`.

---

# Prompt in blocks (`src/prompt/PromptBlocks.hpp/cpp`)

An option of the PROMPT card (the Classic / Blocks switch, docs/70_ui/ui_architecture.md):
the positive prompt is written in six fields instead of one, so that changing the scene
or the outfit is editing one field. Classic stays the default. Built on 2026-12-04 and seen
working in the window on Linux; what is left to check is in `qa.md`.

The blocks, in the order of the fields and of the compiled string:
Character, Outfit, Pose, Scene, Lighting, Style (`prompt_blocks::kNames` / `kLabels`).

## The blocks are a cut of the flat list

```cpp
struct PromptBlock { std::string name; int count = 0; };
struct Prompt { ...; std::vector<PromptBlock> blocks; };   // empty = classic
```

`subject` + `positive`, taken in order as one list, stay the prompt. `blocks` only says
how that list is cut: a name and a number of tokens per block. So:

- a prompt in blocks compiles to the same string as the classic prompt made of the six
  texts joined in order; the compiler, the pipeline and the `parameters` text of the PNG
  do not know about blocks;
- the subject is the first token of the first block that has one;
- whatever reads a prompt and ignores `blocks` sees a normal prompt.

| Function | What it does |
|---|---|
| `fromTexts(texts, negative)` | six texts → `Prompt`; all six blocks are recorded, an empty one with a count of 0 |
| `valid(p)` | the cut is usable: known names, in the order above, none twice, counts that add up to the token list |
| `toTexts(p)` | the six texts of a valid cut (weights written as the compiler writes them) |
| `join(texts)` | the non-empty texts as one classic text |

The negative prompt is one list in both forms.

A cut that is not valid is ignored and the prompt is a classic one. `PromptMerge::merge`
drops the cut (it changes the token list). Quality boosters are appended to a copy at
compile time, after the last block.

## Blocks and chunks

CLIP reads 75 tokens at once; a longer prompt is cut into up to three chunks
(docs/10_pipeline/pipeline_orchestration.md). For a prompt in blocks the cut is placed
between blocks: `prompt_chunks::compileBlocks()` (`src/prompt/PromptChunks.hpp`) packs
the blocks in order into chunks and writes the keyword `BREAK` between two chunks, with
the model's boosters after the last block. So Character and Outfit stay together in the
first chunk where they fit, instead of a cut in the middle of a phrase. A prompt that
fits in one chunk compiles as before, without `BREAK`. A single block longer than a
chunk is cut at a comma like any long text.

The compiled string with its `BREAK` is what the image records (`compiled.positive`, the
`parameters` text); the typed prompt and its blocks are recorded without it.

The card shows the count (`src/prompt/PromptTokenCount.hpp`: `prompt_tokens::stats()`
gives the tokens, the chunks and what falls past the last chunk; weights, `<tags>` and
`BREAK` are not tokens).

## Where blocks go

- **Presets** and the **generation data of the PNG** save the cut with the prompt
  (`"blocks": [{"name": "character", "count": 3}, ...]`, written only for a prompt in
  blocks). A preset or an image saved from Blocks comes back in Blocks, one saved from
  Classic in Classic (`SettingsPanel::setPrompt`, `gallery::ReusePlan::inBlocks`).
- **Enhance** is not offered on a prompt in blocks: it rewrites one text.
- The form of the card is kept in `config.json` (`promptBlocks`).

Not built: a library of saved blocks (a character, a scene, reused across prompts).

---

# JSON serialisation (`src/prompt/PromptJson.hpp`)

Header-only ADL hooks for `nlohmann_json`. Used by the preset system.

`subject` is serialised as a Token object:

```json
{
  "subject": {"value": "girl", "weight": 1.0},
  "positive": [
    {"value": "soft lighting", "weight": 1.0},
    {"value": "85mm",          "weight": 1.3}
  ],
  "negative": [
    {"value": "blurry", "weight": 1.0}
  ]
}
```

A prompt in blocks also has a `blocks` array (above); a wrong-typed or non-fitting one
is dropped and counted as one skipped value.

**Legacy compatibility:** old `presets.json` files where `subject` is a plain string
are loaded automatically — the string is converted to `Token{value, 1.0f}`.

---

# Integration points

## Generation (`ImageGeneratorController::launchGeneration`)

```
SettingsPanel::promptDsl()      ← Classic: parse(positiveArea, negativeArea)
                                  Blocks:  prompt_blocks::fromTexts(blockAreas, negativeArea)
    → Prompt
    → compilePositive(): injectBoosters(dsl, ModelDefaults)   ← dedup against subject + positive
                         + BREAK between blocks when several chunks are needed
    → PromptCompiler::compile(p, modelType)
    → std::string  →  PortraitGeneratorAi::generateFromPrompt()
```

`injectBoosters` is a file-local helper in `ImageGeneratorController.cpp`, shared by
`launchGeneration` and the compiled preview path in `update()`.

## LLM enhancement (`ImageGeneratorController::update`)

```
text at launch → parse → launch DSL
text now       → parse → current DSL
LLM output     → parse → rewrite DSL
mergeRewrite(launch, current, rewrite) → compile(SDXL) → back to the two fields
```

## Preset save (`buildGenerationSettings`)

```
SettingsPanel::promptDsl()
    → GenerationSettings::dsl  →  PresetManager::createFromGeneration()
```

## Preset load (`applyPresetToSettings`)

```
Preset::dsl → SettingsPanel::setPrompt(dsl)
```

A valid cut fills the six block fields and shows Blocks; otherwise the compiled text
(SDXL, neutral form) goes to the classic field. Generation re-compiles with the actual
model type.

---

# UI display (`SettingsPanel`)

Two DSL-derived elements are updated every frame by the controller:

## Token chips

Read-only chip row between positive area and negative label.

- Subject chip: gold border + gold text; weight suffix shown when non-default
- Positive tokens: neutral border; blue border if `weight > 1`, muted if `weight < 1`
- Weight shown as `label 2.0×` when `weight ≠ 1.0`
- Wraps to a second row (max 2 rows)

## Compiled preview

Single muted line directly under the positive area (above the chips), **only visible when SD1.5 is selected**.
Shows the full compiled positive string including quality boosters from `ModelDefaults.qualityBoosters`,
so the user sees exactly what will be sent to the model.
Hidden for SDXL since output matches input.

---

# File map

```
src/prompt/
├── Prompt.hpp         — Token, Prompt structs
├── PromptParser.hpp   — parse() declaration
├── PromptParser.cpp   — parse() + A1111 weight parsing (all tokens including subject)
├── PromptCompiler.hpp — compile(), compileNegative() declarations
├── PromptCompiler.cpp — formatting/ordering only; no semantic injection
├── PromptMerge.hpp    — merge() / mergeRewrite() declarations
├── PromptMerge.cpp    — merge() / mergeRewrite() implementation
├── PromptBlocks.hpp/cpp     — prompt in blocks: fromTexts / valid / toTexts / join
├── PromptChunks.hpp/cpp     — a long prompt cut into chunks of 75 tokens; BREAK; blocks packed into chunks
├── PromptTokenCount.hpp/cpp — CLIP token count of a compiled prompt, with its chunks
└── PromptJson.hpp     — nlohmann_json ADL hooks (header-only)
```
