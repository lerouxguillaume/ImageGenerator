"""The noise levels of a run and the sampler that goes down them: the app's
own (src/sampling/SdScheduler.cpp, SdSampler.cpp), ported line for line, never
a diffusers scheduler. The scalars are computed in float32 as the C++ does;
what is left between the two is the math libraries' own rounding of pow, log,
exp and sqrt (6 parts in ten million on a Karras level, measured). torch is
used for the latents only.

Every schedule and sampler of the app is here. Euler a and LCM add noise at
each step but the last: the app drew it and sends it with the starting noise
(noise_blocks), the engine draws no random number. Both sides are held to one
file of fixed cases, tests/engine/sampling_parity.json: this file by
test_sampling.py, the C++ by the domain tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .failures import BadInput

if TYPE_CHECKING:
    import torch

f32 = np.float32

# The training schedule of both families (scaled linear), as the app's
# ModelConfig has it.
TRAIN_STEPS = 1000
BETA_START = 0.00085
BETA_END = 0.012

SAMPLERS = ("dpmpp_2m", "euler", "euler_a", "lcm")
# Those that add noise at each step but the last.
NOISY = ("euler_a", "lcm")
SCHEDULES = ("karras", "normal", "sgm_uniform")


def check_names(sampler: str, schedule: str) -> None:
    if sampler not in SAMPLERS:
        raise BadInput(f"The sampler \"{sampler}\" is not built in the engine yet.")
    if schedule not in SCHEDULES:
        raise BadInput(f"The schedule \"{schedule}\" is not built in the engine yet.")


def noise_blocks(sampler: str, steps: int) -> int:
    """How many latents of noise a run of this sampler takes from the app: the
    one it starts from, then one for each step but the last when the sampler
    adds noise. The order the app's own loop draws them in, from one stream."""
    return 1 + (max(steps, 1) - 1 if sampler in NOISY else 0)


def alphas_cumprod(steps: int = TRAIN_STEPS, beta_start: float = BETA_START,
                   beta_end: float = BETA_END) -> np.ndarray:
    """buildAlphasCumprod()."""
    sqrt_start, sqrt_end = np.sqrt(f32(beta_start)), np.sqrt(f32(beta_end))
    alphas = np.empty(steps, dtype=f32)
    cum = f32(1.0)
    for t in range(steps):
        frac = f32(t) / f32(steps - 1)
        beta = np.power(sqrt_start + frac * (sqrt_end - sqrt_start), f32(2.0))
        cum = cum * (f32(1.0) - beta)
        alphas[t] = cum
    return alphas


def karras_schedule(alphas: np.ndarray, steps: int) -> np.ndarray:
    """buildKarrasSchedule(): steps + 1 levels, the last one 0."""
    def sigma_of(ab: np.float32) -> np.float32:
        return np.sqrt((f32(1.0) - ab) / ab)

    rho = f32(7.0)
    inv_max = np.power(sigma_of(alphas[-1]), f32(1.0) / rho)
    inv_min = np.power(sigma_of(alphas[0]), f32(1.0) / rho)
    steps = max(steps, 1)
    sigmas = np.zeros(steps + 1, dtype=f32)
    for s in range(steps):
        ramp = f32(s) / f32(steps - 1) if steps > 1 else f32(0.0)
        sigmas[s] = np.power(inv_max + ramp * (inv_min - inv_max), rho)
    return sigmas


def sigma_at_timestep(alphas: np.ndarray, t: np.float32) -> np.float32:
    """sigmaAtTimestep(): the level of a training timestep that may fall
    between two of them, interpolated on the logarithm."""
    def log_sigma(i: int) -> np.float32:
        ab = alphas[i]
        return f32(0.5) * np.log((f32(1.0) - ab) / ab)

    count = len(alphas)
    lo = min(max(int(np.floor(t)), 0), count - 1)
    hi = min(lo + 1, count - 1)
    w = min(max(t - f32(lo), f32(0.0)), f32(1.0))
    return np.exp((f32(1.0) - w) * log_sigma(lo) + w * log_sigma(hi))


def normal_schedule(alphas: np.ndarray, steps: int) -> np.ndarray:
    """buildNormalSchedule(): evenly spaced timesteps from the last to the
    first; one step is the last timestep."""
    last = f32(len(alphas) - 1)
    steps = max(steps, 1)
    sigmas = np.zeros(steps + 1, dtype=f32)
    for s in range(steps):
        ramp = f32(s) / f32(steps - 1) if steps > 1 else f32(0.0)
        sigmas[s] = sigma_at_timestep(alphas, last * (f32(1.0) - ramp))
    return sigmas


def sgm_uniform_schedule(alphas: np.ndarray, steps: int) -> np.ndarray:
    """buildSgmUniformSchedule(): the timesteps of steps + 1 even marks from
    the last to the first, the first timestep itself left out: 4 steps are
    999, 749.25, 499.5, 249.75."""
    last = f32(len(alphas) - 1)
    steps = max(steps, 1)
    sigmas = np.zeros(steps + 1, dtype=f32)
    for s in range(steps):
        sigmas[s] = sigma_at_timestep(alphas, last * (f32(1.0) - f32(s) / f32(steps)))
    return sigmas


def schedule(kind: str, alphas: np.ndarray, steps: int) -> np.ndarray:
    """buildSchedule()."""
    if kind == "karras":
        return karras_schedule(alphas, steps)
    if kind == "normal":
        return normal_schedule(alphas, steps)
    if kind == "sgm_uniform":
        return sgm_uniform_schedule(alphas, steps)
    raise BadInput(f"The schedule \"{kind}\" is not built in the engine yet.")


def sigma_to_timestep(sigma: float, alphas: np.ndarray) -> int:
    """sigmaToTimestep(): the training timestep whose level is nearest."""
    s = f32(sigma)
    ab = f32(1.0) / (f32(1.0) + s * s)
    count = len(alphas)
    lo, hi = 0, count - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if alphas[mid] < ab:
            hi = mid
        else:
            lo = mid + 1
    if 0 < lo < count and alphas[lo - 1] - ab < ab - alphas[lo]:
        return lo - 1
    return min(lo, count - 1)


@dataclass
class SamplerState:
    """What a sampler keeps from one step to the next. A new one for each pass."""
    prev_denoised: torch.Tensor | None = None   # DPM++ 2M: the estimate of the step before
    h_prev: np.float32 = f32(0.0)               # and the size of that step, in log sigma


def dpmpp_2m_step(x: torch.Tensor, denoised: torch.Tensor, sigma: float, sigma_next: float,
                  state: SamplerState) -> torch.Tensor:
    """stepDpmPp2M(): `x` at level `sigma` moved to `sigma_next` (0 after the
    last step), given the clean image the model estimates from it."""
    sig, nxt = f32(sigma), f32(sigma_next)
    ratio = nxt / sig
    coeff = f32(1.0) - ratio
    last = nxt == 0.0
    # No log(sigma / 0) on the last step; h is not used there.
    h = f32(0.0) if last else np.log(sig / nxt)
    if state.prev_denoised is None or last:
        moved = float(ratio) * x + float(coeff) * denoised
    else:
        r = state.h_prev / h
        a = f32(1.0) + f32(1.0) / (f32(2.0) * r)
        b = f32(1.0) / (f32(2.0) * r)
        moved = float(ratio) * x + float(coeff) * (float(a) * denoised - float(b) * state.prev_denoised)
    state.prev_denoised = denoised
    state.h_prev = h
    return moved


def euler_step(x: torch.Tensor, denoised: torch.Tensor, sigma: float, sigma_next: float) -> torch.Tensor:
    """stepToward(): the direction from the clean estimate to x, followed
    down to `sigma_next`."""
    sig = f32(sigma)
    dt = f32(sigma_next) - sig
    return x + (x - denoised) / float(sig) * float(dt)


def euler_a_step(x: torch.Tensor, denoised: torch.Tensor, sigma: float, sigma_next: float,
                 noise: torch.Tensor | None) -> torch.Tensor:
    """Euler a: the step goes down to a level below the next one, and noise
    brings it back up to it: down^2 + up^2 = next^2. No noise on the last step."""
    sig, nxt = f32(sigma), f32(sigma_next)
    s2, n2 = sig * sig, nxt * nxt
    up = min(nxt, np.sqrt(max(n2 * (s2 - n2) / s2, f32(0.0))))
    down = np.sqrt(max(n2 - up * up, f32(0.0)))
    moved = euler_step(x, denoised, sigma, float(down))
    if nxt > 0.0:
        moved = moved + _given(noise, "euler_a") * float(up)
    return moved


def lcm_step(denoised: torch.Tensor, sigma_next: float, noise: torch.Tensor | None) -> torch.Tensor:
    """LCM: the clean estimate itself, with fresh noise up to the next level."""
    nxt = f32(sigma_next)
    if nxt > 0.0:
        return denoised + _given(noise, "lcm") * float(nxt)
    return denoised


def _given(noise: torch.Tensor | None, sampler: str) -> torch.Tensor:
    if noise is None:
        raise ValueError(f"{sampler}: a step that is not the last was given no noise")
    return noise


def step(sampler: str, x: torch.Tensor, denoised: torch.Tensor, sigma: float, sigma_next: float,
         state: SamplerState, noise: torch.Tensor | None = None) -> torch.Tensor:
    """samplerStep(). `noise`: N(0,1) of x's shape, for the samplers that add
    some (NOISY) on a step that is not the last; the others do not read it."""
    if sampler == "dpmpp_2m":
        return dpmpp_2m_step(x, denoised, sigma, sigma_next, state)
    if sampler == "euler":
        return euler_step(x, denoised, sigma, sigma_next)
    if sampler == "euler_a":
        return euler_a_step(x, denoised, sigma, sigma_next, noise)
    if sampler == "lcm":
        return lcm_step(denoised, sigma_next, noise)
    raise BadInput(f"The sampler \"{sampler}\" is not built in the engine yet.")
