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