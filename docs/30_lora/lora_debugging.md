# LoRA Debugging Guide

---

# 0 patches applied

Cause:
- ONNX naming mismatch
- missing external initializers

---

# High miss rate

Cause:
- suffix mismatch
- incorrect Kohya format

---

# Some layers not applied

Read the `LoraInjector` lines of `Image_generator.log`:
- `N of M UNet layer(s) patched`: M counts the layers with an up and a down tensor
- `N unmatched ... layer(s)`: no initializer of that name in the model, or no base weight
- `shape mismatch for ...`: the layer does not fit the model's weight (another base model)
- `N LoHa / LoKr ... layer(s) not applied`: adapter type not supported
- `base weight not found`: neither the companion file nor the model's data file has it
  (data file missing or shorter than the `.onnx` says)

---

# NaN output

Cause:
- fp16 overflow in delta
- broken safetensors conversion

---

# Checklist

- check external index
- check weights file
- check suffix mapping
- verify ModelCacheKey match