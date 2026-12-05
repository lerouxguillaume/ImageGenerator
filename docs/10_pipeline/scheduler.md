# Samplers and noise schedules

A run goes down a list of noise levels (sigmas), one step per level. Two choices decide
how: the **schedule** (which levels) and the **sampler** (how one step is taken). Both
were one fixed pair, DPM++ 2M Karras, until 2026-12-05; that pair is still the default
and gives the same images as before, to the bit (the goldens).

- Schedules: `src/sd/SdScheduler.{hpp,cpp}`.
- Samplers, and the names of both: `src/sd/SdSampler.{hpp,cpp}`.
- Both are free of ONNX Runtime and covered by `domain_tests` (`testScheduler`,
  `testSamplers`).

---

# Schedules (`NoiseSchedule`, `buildSchedule()`)

Each gives `steps + 1` levels, from the model's highest down, the last one 0.

| Id | Shown | Levels |
|---|---|---|
| `karras` | Karras | `buildKarrasSchedule()`: spread by the Karras rule (rho 7), more steps at the low levels where the detail is made. The default. |
| `normal` | Normal | `buildNormalSchedule()`: the levels of training timesteps evenly spaced from the last to the first (between two timesteps, interpolated on the logarithm). More steps at the high levels than Karras. |

`sigmaToTimestep()` maps a level to the nearest training timestep for the UNet, for
both.

---

# Samplers (`Sampler`, `samplerStep()`)

At each step the loop (`denoiseLatent()`, `src/sd/SdDenoise.cpp`) runs the UNet, gets
the clean image it estimates (`denoised`), and calls `samplerStep()` to move the noisy
latent from this level to the next.

| Id | Shown | The step |
|---|---|---|
| `dpmpp_2m` | DPM++ 2M | Uses the estimate of the step before as well (second order). Sharp in few steps. The default. Its arithmetic is kept exactly as it was: the goldens depend on it. |
| `euler` | Euler | One plain step along the direction from the estimate to the latent. Close to DPM++ 2M, a little softer at the same number of steps. |
| `euler_a` | Euler a | Euler "ancestral": steps to a level below the next one, then adds fresh noise to come back up to it. Another image than the two others for the same seed, and one that keeps changing with the number of steps. |

- Only Euler a draws noise during the steps: one value per latent value, at every step
  but the last, from the pipeline's noise source (`randNormal()`), after the starting
  noise. So a seed still gives one image, the same in the window and headless; the
  images of the other samplers do not depend on it.
- `SamplerState` is what a sampler keeps between steps (DPM++ 2M: the last estimate);
  each pass has its own.
- The hires pass uses the same sampler and the same kind of schedule as the base pass.
- Inpainting puts the cells outside the mask back after each step, with any sampler.

---

# Where the choice is

- `GenerationParams::sampler` / `schedule`.
- The window: two rows at the top of the SAMPLING card, `Sampler` (DPM++ 2M | Euler |
  Euler a) and `Schedule` (Karras | Normal), the one in use lit.
- Headless: `--sampler dpmpp_2m|euler|euler_a`, `--schedule karras|normal`; another
  value stops with a line that names the three (the two).
- Presets (`sampler`, `schedule`) and the generation data of an image (`sampler`,
  `schedule`, shown as the `SAMPLER` row of Info); Reuse and `--from-image` put them
  back. A preset or an image made before the choice existed has neither key and reads
  as DPM++ 2M Karras, which is what made it.
- The `parameters` text other tools read: `Sampler: DPM++ 2M Karras`, `Sampler: Euler a`
  (`samplerLabel()`: the name, then ` Karras` on that schedule).
- The choice is not kept across a restart of the app (like the steps): it comes back
  to the default.

---

# Checked (2026-12-05, Linux CUDA)

- The SD 1.5 goldens match exactly on the default pair.
- The six pairs on one SD 1.5 prompt (25 steps): six clean images; DPM++ 2M and Euler
  give the same composition, Euler a another one; the same time per step for all.
- Euler against another implementation: `scripts/golden/pytorch_reference.py --sampler
  euler` lets diffusers' own `EulerDiscreteScheduler` take the steps (its levels, its
  timesteps, its step) from the app's starting noise. `dreamshaper_8`, seed 11, 20
  steps, guidance 7.5: mean difference 0.60 / 255 on Normal and 0.88 on Karras, with
  the same levels to six digits (DPM++ 2M Karras was 0.76 on 2026-12-04).
- In the window: the two rows, Reuse on an Euler a image lights Euler a and Normal, and
  Generate then gives the pixels of that image.

# Not checked

- Euler a against another implementation (its noise would have to be fed to it): its
  step is covered by `testSamplers` only, and its images were looked at.
- SDXL with another pair than the default; hires, Edit, inpainting and ControlNet with
  another sampler; presets in the window; Windows.

# Not built

LCM, Lightning and the other few-step samplers: they also need a run without the
unconditional pass at CFG 1 (`roadmap.md`, "Few-step LoRAs"). DPM++ SDE, UniPC, Heun.
