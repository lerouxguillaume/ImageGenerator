# LoRA System Overview

LoRA is applied at session creation time using ONNX external initializers.

---

# Core idea

- No runtime graph patching
- No inference-time modification
- All injection happens before session creation

---

# Components

- LoraInjector
- LoraParser
- LoraMath
- SdLoraMatch

---

# Flow

safetensors → parse → match → delta compute → inject → session create

Applied: LoRA (linear layers) and LoCon (convolution layers, plain and three-part).
Not applied: LoHa, LoKr (named in the log). See lora_key_format.md and lora_matching.md.
---

# Which files the list offers

`lora_catalog::scan()` (`src/lora/LoraCatalog.{hpp,cpp}`, headless, in the domain tests)
reads the LoRA folder (`config.loraBaseDir`) for the window's LoRA list. A `.safetensors`
file (the extension in any case) is offered when:

- it is at most 2 GB (`kMaxLoraFileBytes`), and
- its header is a LoRA's, or cannot be told (unreadable header, no known key): those are
  listed for every model, under no family.

A file whose header shows a checkpoint, a VAE or a ControlNet is left out, and so is any
file over the limit, whatever its header. Each gives one log line when the folder is
scanned: `LoRA folder: <file> is not listed (<reason>)`.

The folder is scanned at the app's start, when the settings are saved, and when its
files change: once a second the Generate screen compares `lora_catalog::stamp()` (the
name, size and date of each `.safetensors` file) with the one it kept. So a LoRA trained
in the app or copied in by hand is listed without a restart; a file still being copied is
scanned again as it grows, and the trainer's own copy arrives under a `.partial` name the
stamp does not count. A tick and a strength follow their file through a new scan
(`lora_catalog::carriedFrom()`); a new file starts unticked at 1.0.

The reason for the rule: applying a LoRA reads every tensor of the file into memory as
float32 (`loadSafetensors()`), once per component. A 6.5 GB SDXL checkpoint dropped in the
folder and ticked was about 13 GB of RAM before the code found that it holds no LoRA layer.

Not covered: the headless `--lora` flag takes the file it is given, with no such check,
and `loadSafetensors()` still reads every tensor of the file (it has no filter on the
tensor names).
