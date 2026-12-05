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
| `sgm_uniform` | SGM uniform | `buildSgmUniformSchedule()`: evenly spaced timesteps too, but `steps + 1` marks with the lowest left out, so the last step starts much higher (4 steps: timesteps 999, 749, 500, 250). What the few-step models were trained with. |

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

| `lcm` | LCM | Takes the estimate as the image, then adds fresh noise to come back up to the next level. For the few-step models and LoRAs only: a blur on any other model. |

- Only Euler a and LCM draw noise during the steps: one value per latent value, at every step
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
  Euler a | LCM) and `Schedule` (Karras | Normal | SGM uniform), the one in use lit.
  The lists are `kSamplers` / `kSchedules` (`SdSampler.hpp`): one more entry there is
  one more button.
- Headless: `--sampler dpmpp_2m|euler|euler_a|lcm`, `--schedule
  karras|normal|sgm_uniform`; another value stops with a line that names them.
- Presets (`sampler`, `schedule`) and the generation data of an image (`sampler`,
  `schedule`, shown as the `SAMPLER` row of Info); Reuse and `--from-image` put them
  back. A preset or an image made before the choice existed has neither key and reads
  as DPM++ 2M Karras, which is what made it.
- The `parameters` text other tools read: `Sampler: DPM++ 2M Karras`, `Sampler: Euler a`
  (`samplerLabel()`: the name, then ` Karras` or ` SGM Uniform` on those schedules).
- The choice is not kept across a restart of the app (like the steps): it comes back
  to the default.

---

# Few-step models and LoRAs

A model or a LoRA trained to give an image in 4 to 8 steps (Lightning, LCM, Hyper-SD,
DMD2). A LoRA of that kind is a LoRA like another: ticked in the LoRA list at strength
1, it loads through the usual merge (docs/30_lora/). Nothing in the app knows a model
or a LoRA is of that kind: the settings are the user's to set, and wrong ones give a
poor image, not an error.

| What | Sampler | Schedule | Steps | CFG |
|---|---|---|---|---|
| LCM LoRA (SD 1.5) | LCM | SGM uniform | 4 to 8 | 1 (to 1.5) |
| Lightning checkpoint or LoRA (SDXL) | Euler | SGM uniform | the number it was made for (4, 8), or a few more | 1 |

At CFG 1 each step makes one UNet run instead of two and the negative prompt is not
used (docs/10_pipeline/cfg_guidance.md). Above 1 both runs are made again.

Measured on 2026-12-05 (Linux CUDA, 12 GB, the denoising alone):

| Run | Steps | Time |
|---|---|---|
| SD 1.5, 512 x 512, DPM++ 2M Karras, CFG 7 | 25 | 2.3 s |
| the same model + LCM LoRA, LCM, SGM uniform, CFG 1 | 4 / 6 | 0.19 s / 0.27 s |
| the same, CFG 1.5 | 8 | 0.90 s |
| SDXL (`juggernautXL_ragnarokBy`), 1024 x 1024, DPM++ 2M Karras, CFG 7 | 20 | 7.5 s |
| the same model + Lightning 4-step LoRA, Euler, SGM uniform, CFG 1 | 4 / 6 | 0.74 s / 1.12 s |
| SDXL Lightning checkpoint, DPM++ 2M Karras, CFG 2 | 6 | 2.2 s |
| the same, Euler, SGM uniform, CFG 1 | 4 / 6 | 0.75 s / 1.12 s |

The load of the model, the text encoders and the VAE are not shorter: a whole headless
SDXL run stays at 30 to 50 s, most of it the load (and the merge of the LoRA).

What was seen on these runs (one prompt, one seed): the LCM LoRA on SD 1.5 gives a
clean, slightly smoother image at 4 and 6 steps. Lightning with Euler keeps the detail
of the 20-step image; Lightning with LCM is clean but flat. LCM with no few-step LoRA
is a blur. The Lightning checkpoint with DPM++ 2M Karras at CFG 2, as it was run
before, looks over-sharpened next to Euler at CFG 1.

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

- The few-step runs of the section above; both goldens (SD 1.5 and SDXL) match exactly
  after them. In the window: the four and three buttons, Reuse on an LCM image lights
  LCM and SGM uniform and puts the slider at `1.0, no negative prompt`, and the slider
  gives 1.5, 2.4 and 7.0.

# Not checked

- LCM and the run at CFG 1 against another implementation; Hyper-SD and DMD2 LoRAs
  (none was tried); a few-step LoRA beside a style LoRA; few-step with hires, Edit,
  inpainting or ControlNet.
- Euler a against another implementation (its noise would have to be fed to it): its
  step is covered by `testSamplers` only, and its images were looked at.
- SDXL with another pair than the default; hires, Edit, inpainting and ControlNet with
  another sampler; presets in the window; Windows.

# Not built

DPM++ SDE (the sampler some Lightning checkpoints name), UniPC, Heun. No setting is
proposed when a few-step LoRA is ticked.
