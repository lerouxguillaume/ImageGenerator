                                                                 # LoRA Matching System

Matches LoRA keys to ONNX tensors.

---

# Method

1. Strip prefix (te/te1/te2/unet) and keep the component it names
2. Normalize key (LDM UNet block names → diffusers names, see lora_key_format.md)
3. Build suffix index
4. O(1) lookup

---

Each injector is given its component (`applyLoras(..., LoraComponent)`) and only looks at
that component's layers. The log line reads `N of M <component> layer(s) patched`, and
`unmatched` counts only layers of that component.

---

# Matching rule

Longest suffix match wins.

---

# Failure cases

- no match → skipped tensor
- ambiguity → warning logged

---

# Base weight of a matched layer

1. the companion `<stem>_weights.safetensors` (linear weights, and the SD 1.5 `proj_in` /
   `proj_out`)
2. else the model's own data file: `readExternalTensor()` reads the initializer at the
   `location` / `offset` / `length` the `.onnx` records for it (`ExternalTensorMeta`),
   and upcasts fp16 to fp32

The second source is what makes the convolutions of a LoCon (resnet `conv1` / `conv2` /
`conv_shortcut`, down and up samplers) apply without a re-import: the companion file does
not hold them (adding them would be about 1 GB more per SD 1.5 model). The log says how
many came from there (`N base weight(s) read from the model's data file`). It also covers
a model exported before `proj_in` / `proj_out` were added to the companion.

A layer is applied only if its change has the element count of the base weight and the
same first (output) dimension.

Checked on the Linux CUDA build, 2026-12-03, `perfectdeliberate_v5SD15` with
`Warrior_Couture.safetensors` (LyCORIS, three-part convolutions): 278 of 278 UNet layers
patched, 64 base weights read from the data file; before, 214 of 278. Not checked: the
values against a reference implementation (the three-part formula is covered by the
domain tests against the sum written out), a LoCon in the plain form, any SDXL LoCon,
and Windows.
