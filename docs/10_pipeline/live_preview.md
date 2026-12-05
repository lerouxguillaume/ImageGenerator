# Live preview

During the denoising steps the window shows the image forming. Built on 2026-12-05.

---

# What is shown

At each step the denoising loop computes the clean image it is heading for (`denoised`
in `src/sd/SdDenoise.cpp`, the estimate the step formula uses). That estimate is turned
into a small picture, one pixel per latent cell (64 × 64 for a 512 px image, 128 × 128
for a 1024 px one), by a fixed mix of the four latent channels: red, green and blue are
each a weighted sum of the four, one matrix per model family
(`preview::toFrame`, `src/preview/LatentPreview.cpp`). No model is run and nothing goes
to the graphics card: the VAE is not used. The matrices are the usual one-layer
approximation of the VAE decoder, with the values the other Stable Diffusion tools use
for their own previews.

So the preview has the shapes and about the colours of the image, at an eighth of its
size. It is not the image: fine detail, exact colours and faces come from the VAE
decode at the end. On SDXL the colours are a little duller than the final image's.

The first steps show a blurred guess that changes a lot; from about a third of the
steps the composition is settled.

---

# From the generation thread to the window

- `preview::Slot` (`src/preview/LatentPreview.hpp`) holds one frame under a mutex.
  `put()` replaces it, `take(frame, seen)` gives it when it is newer than the one
  already seen, `clear()` leaves an empty frame (nothing to show any more).
- `RunHooks::preview` (`src/sd/SdRun.hpp`) points at the slot, or is null (headless
  runs). `RunHooks::showEstimate()` is called by `denoiseLatent()` at every step, so the
  hires pass is previewed too, at its own size. `RunHooks::startImage()` empties the
  slot: the second image of a batch does not start on the last frame of the first.
- `runPipeline(..., preview)` and `GenerationProgress::preview` carry the pointer;
  `GenerationService::run()` empties the slot when the run ends, whatever the end.
- `ResultPanel::generationPreview` is the slot. `ResultPanel::render()` picks the frame
  up while the generating view is drawn, loads it into `previewTexture_` (smoothed) and
  draws it fitted in the panel. With a frame the progress box is at the bottom of the
  panel instead of its centre.

The result of a run does not depend on the preview: the loop only reads `denoised`.
The goldens match with it.

---

# Checked (2026-12-05, Linux CUDA, the window under a nested display)

- SD 1.5 at 1024 × 1024 (slow enough to look at): a blurred lighthouse at step 4, the
  final composition and colours at step 15.
- SDXL at 1024 × 1024: the final composition at step 16, colours a little duller.
- A run started after another one shows no frame until its own first step.

# Not checked

- The hires pass, an Edit, an inpainting run, a batch of several images, a cancel.
- Windows.
