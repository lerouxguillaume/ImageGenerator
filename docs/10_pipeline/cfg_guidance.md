# CFG Guidance

Classifier-Free Guidance blending and rescale.

---

# Standard CFG

Two UNet passes per step (batch=1 each):
- uncond pass → `u_eps`
- cond pass → `c_eps`

Blend formula:
```
eps = u_eps * (1 - neg_scale) + guidance_scale * c_eps
```

When `neg_guidance_scale == guidance_scale`, this is identical to the standard form:
```
eps = u_eps + guidance_scale * (c_eps - u_eps)
```

---

# Guidance 1: one UNet run per step

When both scales are exactly 1 the blend is the conditional result itself
(`0 x u_eps + 1 x c_eps`, and the rescale is by 1), so `runUNetCFG()` does not make the
unconditional run: half the time per step. The negative prompt is still encoded but
nothing reads it. The log line of the step says `(cond only: guidance 1)`.

This is what the few-step models and LoRAs are run at (docs/10_pipeline/scheduler.md,
"Few-step models and LoRAs"). The CFG slider says `1.0, no negative prompt` there; it
moves by 0.1 below 3 and by 0.5 above. A ControlNet then runs once per step too.

---

# Split CFG (`neg_guidance_scale`)

`GenerationParams.negativeGuidanceScale` (default `0.0f`):
- `<= 0` → use `guidance_scale` for both directions (standard CFG)
- `> 0` → independent scale for uncond weight

Set in `SdPipeline.cpp`:
```cpp
cond.neg_guidance_scale = (params.negativeGuidanceScale > 0.0f)
                            ? params.negativeGuidanceScale
                            : params.guidanceScale;
```

`Conditioning.neg_guidance_scale` (`src/sd/SdTypes.hpp`) defaults to `8.0f` (only used when explicitly set via params).

---

# CFG Rescale (`cfg_rescale`)

Lin et al. 2023 — prevents oversaturation at high guidance scales.

`GenerationParams.cfgRescale` (default `0.0f` = off). Typical value: `0.7`.

When enabled, rescales blended `eps` so its stddev matches conditional `eps`, then blends back:
```
phi = std(c_eps) / std(eps)
eps = (r * phi + (1 - r)) * eps
```
where `r = cfg_rescale`.

Implemented in `runUNetCFG()` (`src/sd/SdUNet.cpp`).

---

# Rules

- Do NOT set `Conditioning.neg_guidance_scale` anywhere else — it is set by `SdPipeline.cpp` from `GenerationParams`
- `cfg_rescale = 0.0f` disables rescale entirely — skip the stddev computation
