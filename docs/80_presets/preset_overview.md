# Preset System

Allows users to save, apply, update, and duplicate named generation configurations.

---

# Data model

## `Preset` (`src/presets/Preset.hpp`)

Plain data struct persisted to `presets.json`:

| Field | Type | Notes |
|---|---|---|
| `id` | `std::string` | Unique identifier (`"preset_<ms>"`) |
| `name` | `std::string` | User-facing label |
| `dsl` | `Prompt` | Full prompt DSL — source of truth for prompts |
| `steps` | `int` | Denoising steps |
| `cfg` | `float` | CFG / guidance scale |
| `sampler` | `Sampler` | Saved as its id (`dpmpp_2m`, `euler`, `euler_a`); absent = DPM++ 2M |
| `schedule` | `NoiseSchedule` | Saved as its id (`karras`, `normal`); absent = Karras |
| `modelId` | `std::string` | Stable model id (matches `SettingsPanel::ModelEntry::id`) |
| `width` | `int` | Output width in pixels; 0 = model default |
| `height` | `int` | Output height in pixels; 0 = model default |
| `control` | `PresetControl` | The CONTROLNET card, only when it was on with an image (`enabled`), as a `controlnet::CardSettings` (`settings`); JSON block `controlnet` (`id`, `image`, `method`, `edgeDetail`, `strength`, and `detector` when a pose detector was chosen; `detectEdges` in files written before 2026-12-05 is still read), absent otherwise. A preset without it turns the card off when applied (docs/10_pipeline/controlnet.md, "The window") |
| `regions` | `PresetRegions` | The REGIONS card, only when it was on with a text (`enabled`), as a `region::Card` (`card`); JSON block `regions`: `layout` (`columns2`, `columns3`, `rows2`) and `texts`, one prompt per part in the shape of `dsl` (positive side only), absent otherwise. A layout that is not known is dropped and counted as one skipped value. A preset without it turns the card off when applied (docs/10_pipeline/regional_prompt.md, "The window") |
| `createdAt` | `uint64_t` | Unix seconds at creation |

Raw `basePrompt`/`negativePrompt` strings are gone. The `Prompt` DSL (`src/prompt/Prompt.hpp`)
is the single source of truth. See `docs/85_prompt/prompt_dsl.md`.

## `GenerationSettings` (`src/presets/Preset.hpp`)

Lightweight snapshot of current UI state; used as input to `PresetManager` methods.
Intentionally decoupled from `SettingsPanel` to avoid circular includes.

| Field | Type | Notes |
|---|---|---|
| `dsl` | `Prompt` | Parsed DSL from current text areas |
| `modelId` | `std::string` | Model folder basename |
| `steps` | `int` | |
| `cfg` | `float` | |
| `sampler` | `Sampler` | |
| `schedule` | `NoiseSchedule` | |
| `width` | `int` | |
| `height` | `int` | |
| `control` | `PresetControl` | The card, when on with an image |
| `presetId` | `std::string` | Empty if no preset is active |

---

# PresetManager (`src/presets/PresetManager.hpp/cpp`)

Owned by `ImageGeneratorController` as a value member (`presetManager`).
Loads `presets.json` on construction; saves after every mutation.

Loading is tolerant per value (the same rules apply to `config.json` in `AppConfig::load`,
both built on `JsonFileIO::readField`):

- a wrong-typed value (`"steps": "30"`, a non-array `positive`, a malformed token) is
  ignored — that field keeps its default, the rest of the preset and all other presets load
- a non-object array entry is dropped
- an unparsable file, or one that is not a JSON array, gives an empty list
- whenever anything was dropped, the original file is first copied to
  `presets.json.corrupt` (`config.json.corrupt` for the config), because the next save
  rewrites the file from memory and the rotating `.bak` only survives one save. The reason
  is logged at error level. The copy of an earlier repair is not replaced: the next one
  is `.corrupt.2`, then `.corrupt.3` (`JsonFileIO::preserveCorrupt`; a broken file read
  twice with no save between is copied once). A file that is not JSON at all is never copied to `.bak`
  (`JsonFileIO::atomicWrite`): the `.bak` of the save before stays, as the last good copy.
- `config.json` only: a file that is not a JSON object is read from `config.json.bak`
  when that one is (`AppConfig::load`; the log says "values taken from"), and those
  values are written to `config.json` at once (until 2026-12-08 at the next save only:
  with no setting changed the file stayed broken and was repaired at every start, QA
  pass 20). They are the values of the save before the last one. A wrong-typed value does not send the load to the `.bak`: it
  costs that value. With no usable `.bak`: the defaults.

`applyPresetToSettings` is implemented in `src/presets/PresetApply.cpp`, apart from
`PresetManager.cpp`, so the load/save logic has no UI dependency and is built into
`domain_tests`.

## Core methods

```cpp
// Create a new preset from a GenerationSettings snapshot.
Preset createFromGeneration(const GenerationSettings& gen, const std::string& name);

// Overwrite an existing preset's data fields (preserves id, name, createdAt).
void updateFromGeneration(const std::string& presetId, const GenerationSettings& gen);

// Copy a preset under a new name with a fresh id and createdAt.
Preset duplicatePreset(const std::string& presetId, const std::string& newName);

std::optional<Preset>      getPreset(const std::string& id) const;
const std::vector<Preset>& getAllPresets() const;
```

## Behaviour rules

- Applying a preset **replaces** all settings (no merge)
- Editing settings after applying a preset does **not** modify the preset
- Updating a preset is always **explicit** — no implicit mutation

---

# Storage

File: `presets.json` (working directory)  
Format: JSON array of preset objects, pretty-printed with 4-space indent.

Missing file → start empty (logged at INFO).  
Corrupt/invalid JSON → start empty (logged at ERROR).

## JSON format

```json
[
  {
    "id": "preset_1713432000000",
    "name": "Cinematic portrait",
    "dsl": {
      "subject": {"value": "girl", "weight": 1.0},
      "positive": [
        {"value": "soft lighting", "weight": 1.0},
        {"value": "85mm",          "weight": 1.3}
      ],
      "negative": [
        {"value": "blurry", "weight": 1.0}
      ]
    },
    "steps": 30,
    "cfg": 7.0,
    "modelId": "sdxl-base",
    "width": 1024,
    "height": 1024,
    "createdAt": 1713432000
  }
]
```

**Notes on migration:**
- Old `presets.json` files with `basePrompt`/`negativePrompt` string fields load with an empty DSL (silently ignored). Resave to migrate.
- Old files where `subject` is a plain string are auto-converted to `{"value": "...", "weight": 1.0}` on load.

---

# Integration

## Applying a preset to the settings panel

```cpp
void applyPresetToSettings(const Preset& preset, SettingsPanel& panel);
```

Free function declared in `PresetManager.hpp`, defined in `PresetManager.cpp`.

Sets:
- the prompt, through `panel.setPrompt(preset.dsl)`: a preset saved from the Blocks form
  of the PROMPT card fills the six block fields and shows Blocks; any other one fills
  the classic field (`PromptCompiler::compile(preset.dsl, ModelType::SDXL)`) and shows
  Classic. The negative field is set in both cases (docs/85_prompt/prompt_dsl.md)
- `panel.generationParams.numSteps`, `guidanceScale`, `width`, `height`
- `panel.selectedModelIdx` (linear scan of `panel.models` matching `preset.modelId` against `ModelEntry::id`)
- `panel.activePresetId`

SDXL (neutral) form is used for display. The correct model-specific compilation is
applied fresh at generation time via `launchGeneration`.

If `modelId` matches no `ModelEntry::id` in `panel.models`, `selectedModelIdx` is left
unchanged and a warning is logged.

## Building a GenerationSettings snapshot from the view

The controller's `buildGenerationSettings(view)` helper captures current state:

```cpp
GenerationSettings gs;
gs.dsl     = sp.promptDsl();   // with the cut into blocks when the card is in Blocks
gs.modelId = sp.currentModel() ? sp.currentModel()->id : std::string{};
gs.steps   = sp.generationParams.numSteps;
gs.cfg     = sp.generationParams.guidanceScale;
gs.width   = sp.generationParams.width;
gs.height  = sp.generationParams.height;
gs.presetId = sp.activePresetId;
```

## Tracking active preset

`SettingsPanel::activePresetId` (empty string) indicates which preset is currently applied.
Set by `applyPresetToSettings`; the controller also sets it after `createFromGeneration`.
`MenuBar` displays a ✓ next to the active preset in the dropdown.

---

# ID generation

IDs are millisecond-precision Unix timestamps prefixed with `"preset_"`; when a preset already has that id (two made in the same millisecond) the number is moved forward until it is free.
Collision is not possible in normal interactive use.
