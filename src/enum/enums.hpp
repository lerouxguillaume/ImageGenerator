#pragma once
#include <cstdint>

// ─── Inference ────────────────────────────────────────────────────────────────

// Diffusion model architecture. Drives resolution (512 vs 1024), dual text encoder,
// and SDXL-specific UNet inputs (text_embeds, time_ids).
enum class ModelType : std::uint8_t { SD15, SDXL };

// How a hires-fix refinement pass grows the base latent before its second
// denoise.
//   Pixel  — decode base → upscale the sharp RGB → re-encode. Anchors pass 2 on
//            a sharp low-freq structure so it ADDS detail. The good default.
//   Latent — bilinear upscale of the 4-ch latent directly. Cheaper (no extra
//            decode+encode) but off-manifold: the VAE amplifies the interpolation
//            into blur and pass 2 preserves it (measured softer than a plain
//            bicubic upscale). Kept for models without a VAE encoder / for A/B.
//   Upscaler — as Pixel, with an upscaler model (Real-ESRGAN family) in place
//            of the plain resize: decode → model (x4) → shrink to the hires
//            size → re-encode. Needs the VAE encoder like Pixel, and an
//            upscaler file (docs/10_pipeline/upscaler.md).
enum class UpscaleMode : std::uint8_t { Pixel, Latent, Upscaler };

// The step formula of the denoising loop (docs/10_pipeline/scheduler.md).
//   DpmPp2M — DPM++ 2M: uses the estimate of the step before. The default.
//   Euler   — one plain step along the estimate. Softer, needs more steps.
//   EulerA  — Euler "ancestral": steps a little further down and puts fresh
//             noise back at every step. More varied, never settles: the image
//             keeps changing with the number of steps.
//   Lcm     — for the few-step models and LoRAs (LCM, DMD2, also Lightning):
//             jumps to the clean estimate, then adds fresh noise to come back
//             up to the next level. 4 to 8 steps; poor on a model that is not
//             made for it.
enum class Sampler : std::uint8_t { DpmPp2M, Euler, EulerA, Lcm };

// How the noise levels of the steps are spread between the highest and zero.
//   Karras — more steps at the low levels, where the detail is made. The default.
//   Normal — the levels of evenly spaced training timesteps.
//   SgmUniform — evenly spaced timesteps too, counted so that the last step
//            starts higher (no step is spent at the lowest level). What the
//            few-step models (Lightning, Hyper-SD) were trained with.
enum class NoiseSchedule : std::uint8_t { Karras, Normal, SgmUniform };

// Inpainting: what the painted area starts from (docs/10_pipeline/inpainting.md).
//   Original     — the source image as it is. Below full strength its large
//                  shapes come back in the new content.
//   Surroundings — the colours around the area, spread over it before the run:
//                  what was there is gone, its light and colours stay.
enum class MaskFill : std::uint8_t { Original, Surroundings, Colour, Noise };

// Stage reported by the generation thread to the UI thread via atomic<GenerationStage>.
// Generation cycles: LoadingModel → EncodingText → (EncodingImage) → Denoising
//   → (HiresUpscaling) → (HiresDenoising) → DecodingImage → Done.
// The Upscale action on a finished image: Upscaling → Done.
// A contact sheet from marked images: ComposingSheet → Done.
// The Detail action: DetectingFaces, then for each face the stages of an Edit.
// Values are runtime-only (shared between threads within one process, never
// persisted), so inserting HiresDenoising mid-enum is safe.
enum class GenerationStage : int {
    Idle = 0,
    DetectingPose,    // a detector reads the ControlNet's image, before the model is loaded: a pose
    EstimatingDepth,  // the same: depth
    DetectingFaces,   // the Detail action: the detector looks for the faces of the image
    LoadingModel,
    EncodingText,
    EncodingImage,    // img2img VAE encode only
    Denoising,        // step counter is meaningful while in this stage
    HiresUpscaling,   // hires-fix, Upscaler mode: the upscaler model runs on the base image
    HiresDenoising,   // hires-fix pass-2 denoise at the upscaled resolution
    DecodingImage,
    Upscaling,        // the Upscale action: the step counter counts tiles
    ComposingSheet,   // a contact sheet is made from marked images: no steps
    Recolouring,      // the painted area of the Edit source is recoloured: no steps
    Done
};
