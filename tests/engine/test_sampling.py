"""The ported schedules and samplers (engine/sampling.py): what the port must
hold by itself, and its parity with the C++ on the fixed cases of
sampling_parity.json, which the domain tests hold the C++ to and write
(`domain_tests models sampling --debug-write-parity`)."""
import json
import math
import os

import numpy as np
import pytest
import torch

from engine import sampling
from engine.failures import BadInput


def test_the_training_schedule():
    alphas = sampling.alphas_cumprod()
    assert alphas.dtype == np.float32 and len(alphas) == 1000
    assert np.all(np.diff(alphas) < 0)
    # The two ends of Stable Diffusion's noise levels.
    assert math.sqrt((1 - alphas[-1]) / alphas[-1]) == pytest.approx(14.6146, abs=1e-2)
    assert math.sqrt((1 - alphas[0]) / alphas[0]) == pytest.approx(0.0292, abs=1e-3)


def test_the_karras_levels():
    alphas = sampling.alphas_cumprod()
    sigmas = sampling.karras_schedule(alphas, 20)
    assert sigmas.dtype == np.float32 and len(sigmas) == 21
    assert sigmas[0] == pytest.approx(14.6146, abs=1e-2)
    assert sigmas[19] == pytest.approx(0.0292, abs=1e-3)
    assert sigmas[20] == 0.0
    assert np.all(np.diff(sigmas) < 0)
    # The formula, in double.
    hi, lo = float(sigmas[0]) ** (1 / 7), float(sigmas[19]) ** (1 / 7)
    assert float(sigmas[7]) == pytest.approx((hi + 7 / 19 * (lo - hi)) ** 7, rel=1e-5)


def test_one_step_is_the_highest_level():
    alphas = sampling.alphas_cumprod()
    for steps in (1, 0):
        sigmas = sampling.karras_schedule(alphas, steps)
        assert len(sigmas) == 2 and sigmas[1] == 0.0 and np.isfinite(sigmas[0])
        assert sigmas[0] == pytest.approx(14.6146, abs=1e-2)


def test_a_level_to_its_timestep():
    alphas = sampling.alphas_cumprod()

    def sigma_at(t):
        return math.sqrt((1 - alphas[t]) / alphas[t])

    for t in (0, 1, 250, 500, 998, 999):
        assert sampling.sigma_to_timestep(sigma_at(t), alphas) == t
    assert sampling.sigma_to_timestep(1000.0, alphas) == 999
    assert sampling.sigma_to_timestep(0.0, alphas) == 0
    # Between two timesteps: the nearest in alpha.
    between = math.sqrt(sigma_at(500) * sigma_at(501))
    assert sampling.sigma_to_timestep(between, alphas) in (500, 501)


def test_dpmpp_2m_against_its_formula():
    torch.manual_seed(1)
    x = torch.randn(1, 4, 2, 2)
    estimates = [torch.randn(1, 4, 2, 2) for _ in range(3)]
    sigmas = [10.0, 4.0, 1.0, 0.0]
    state = sampling.SamplerState()

    # First step: no estimate before it.
    x1 = sampling.step("dpmpp_2m", x, estimates[0], sigmas[0], sigmas[1], state)
    assert torch.allclose(x1, 0.4 * x + 0.6 * estimates[0], atol=1e-6)

    # Second step: the two estimates, by the sizes of the two steps.
    x2 = sampling.step("dpmpp_2m", x1, estimates[1], sigmas[1], sigmas[2], state)
    r = math.log(10.0 / 4.0) / math.log(4.0 / 1.0)
    mixed = (1 + 1 / (2 * r)) * estimates[1] - (1 / (2 * r)) * estimates[0]
    assert torch.allclose(x2, 0.25 * x1 + 0.75 * mixed, atol=1e-5)

    # Last step: the estimate itself.
    x3 = sampling.step("dpmpp_2m", x2, estimates[2], sigmas[2], sigmas[3], state)
    assert torch.equal(x3, estimates[2])


def test_the_normal_and_sgm_uniform_levels():
    alphas = sampling.alphas_cumprod()

    def sigma_at(t: int) -> float:
        return math.sqrt((1 - alphas[t]) / alphas[t])

    normal, karras = sampling.normal_schedule(alphas, 20), sampling.karras_schedule(alphas, 20)
    assert normal.dtype == np.float32 and len(normal) == 21 and normal[20] == 0.0
    assert np.all(np.diff(normal) < 0)
    # The ends of the Karras levels, and higher in between.
    assert normal[0] == pytest.approx(sigma_at(999), rel=1e-5) and normal[19] == pytest.approx(sigma_at(0), rel=1e-5)
    assert normal[10] > karras[10]
    # Five steps fall on timesteps between two: the logarithm is what is interpolated.
    between = sampling.normal_schedule(alphas, 5)[1]              # timestep 749.25
    assert float(between) == pytest.approx(math.exp(0.75 * math.log(sigma_at(749)) + 0.25 * math.log(sigma_at(750))),
                                           rel=1e-5)

    # SGM uniform: the same highest level, the lowest mark left out.
    sgm = sampling.sgm_uniform_schedule(alphas, 4)
    assert sgm.dtype == np.float32 and len(sgm) == 5 and sgm[4] == 0.0 and np.all(np.diff(sgm) < 0)
    assert sgm[0] == normal[0]
    assert [sampling.sigma_to_timestep(float(s), alphas) for s in sgm[:4]] == [999, 749, 500, 250]
    assert sgm[3] > 10 * sampling.normal_schedule(alphas, 4)[3]

    for build in (sampling.normal_schedule, sampling.sgm_uniform_schedule):
        for steps in (1, 0):
            one = build(alphas, steps)
            assert len(one) == 2 and one[1] == 0.0 and one[0] == pytest.approx(14.6146, abs=1e-2)
    for kind, build in (("karras", sampling.karras_schedule), ("normal", sampling.normal_schedule),
                        ("sgm_uniform", sampling.sgm_uniform_schedule)):
        assert np.array_equal(sampling.schedule(kind, alphas, 7), build(alphas, 7))


def test_euler_against_its_formula():
    torch.manual_seed(2)
    clean, eps = torch.randn(1, 4, 2, 2), torch.randn(1, 4, 2, 2)
    state = sampling.SamplerState()
    # A model that knows the clean image is led to it plus the next level of the same noise.
    x = sampling.step("euler", clean + 8.0 * eps, clean, 8.0, 3.0, state)
    assert torch.allclose(x, clean + 3.0 * eps, atol=1e-5)
    # Any estimate: x + (x - estimate) / sigma x (next - sigma).
    other = torch.randn(1, 4, 2, 2)
    assert torch.allclose(sampling.step("euler", x, other, 3.0, 1.0, state), x + (x - other) / 3.0 * (1.0 - 3.0),
                          atol=1e-6)
    assert torch.allclose(sampling.step("euler", x, other, 3.0, 0.0, state), other, atol=1e-6)
    assert state.prev_denoised is None            # it keeps nothing between two steps


def test_euler_a_and_lcm_against_their_formulas():
    torch.manual_seed(3)
    clean, eps, noise = torch.randn(1, 4, 2, 2), torch.randn(1, 4, 2, 2), torch.randn(1, 4, 2, 2)
    state = sampling.SamplerState()
    up = math.sqrt(9.0 * (64.0 - 9.0) / 64.0)
    down = math.sqrt(9.0 - up * up)
    assert down < 3.0
    # Euler a: down below the next level along the noise x holds, then the
    # given noise brings the level back up to it.
    x = sampling.step("euler_a", clean + 8.0 * eps, clean, 8.0, 3.0, state, noise)
    assert torch.allclose(x, clean + down * eps + up * noise, atol=1e-5)
    # The last step adds none and ends on the estimate; its noise is not read.
    assert torch.allclose(sampling.step("euler_a", x, clean, 3.0, 0.0, state, None), clean, atol=1e-6)
    # LCM: the estimate plus the noise at the next level, whatever x was.
    assert torch.equal(sampling.step("lcm", x, clean, 8.0, 3.0, state, noise), clean + noise * 3.0)
    assert torch.equal(sampling.step("lcm", x, clean, 3.0, 0.0, state, None), clean)
    # A step that is not the last and was given none is a fault of the caller's.
    for sampler in sampling.NOISY:
        with pytest.raises(ValueError, match=sampler):
            sampling.step(sampler, x, clean, 8.0, 3.0, state, None)
    # The others do not read it.
    for sampler in ("dpmpp_2m", "euler"):
        assert torch.equal(sampling.step(sampler, x, clean, 8.0, 3.0, sampling.SamplerState(), noise),
                           sampling.step(sampler, x, clean, 8.0, 3.0, sampling.SamplerState(), None))


def test_how_much_noise_a_run_takes():
    assert [sampling.noise_blocks(s, 20) for s in sampling.SAMPLERS] == [1, 1, 20, 20]
    assert sampling.noise_blocks("lcm", 1) == 1 and sampling.noise_blocks("euler_a", 0) == 1


def test_a_name_that_is_not_the_apps_is_refused():
    with pytest.raises(BadInput, match="ddim"):
        sampling.check_names("ddim", "karras")
    with pytest.raises(BadInput, match="ddim"):
        sampling.step("ddim", torch.zeros(1), torch.zeros(1), 2.0, 1.0, sampling.SamplerState())
    with pytest.raises(BadInput, match="exponential"):
        sampling.check_names("dpmpp_2m", "exponential")
    with pytest.raises(BadInput, match="exponential"):
        sampling.schedule("exponential", sampling.alphas_cumprod(), 4)
    for sampler in ("dpmpp_2m", "euler", "euler_a", "lcm"):
        for kind in ("karras", "normal", "sgm_uniform"):
            sampling.check_names(sampler, kind)


# ── The same numbers as the C++ ──────────────────────────────────────────────

def parity() -> dict:
    with open(os.path.join(os.path.dirname(__file__), "sampling_parity.json"), encoding="utf-8") as f:
        return json.load(f)


def close(mine, theirs) -> bool:
    """To the rounding of two math libraries, added up over the steps: one
    part in a hundred thousand, and as much of 1 for the values near 0 (the
    C++ test's own measure, with what was measured beside it)."""
    a, b = np.asarray(mine, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= 1e-5 * np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)))


def test_the_schedules_are_the_apps():
    alphas = sampling.alphas_cumprod()
    cases = parity()["schedules"]
    assert {(c["schedule"], c["steps"]) for c in cases} == {(kind, steps) for kind in sampling.SCHEDULES
                                                           for steps in (1, 4, 20, 30)}
    for case in cases:
        sigmas = sampling.schedule(case["schedule"], alphas, case["steps"])
        assert close(sigmas, case["sigmas"]), case["schedule"]
        # From the file's own levels: a level rounded another way is not what is tested here.
        timesteps = [sampling.sigma_to_timestep(s, alphas) for s in case["sigmas"][:-1]]
        assert timesteps == case["timesteps"], case["schedule"]
        assert [sampling.sigma_to_timestep(float(s), alphas) for s in sigmas[:-1]] == case["timesteps"]


def test_the_samplers_are_the_apps():
    alphas = sampling.alphas_cumprod()
    runs = parity()["runs"]
    assert {r["sampler"] for r in runs} == set(sampling.SAMPLERS)
    for run in runs:
        sigmas = sampling.schedule(run["schedule"], alphas, len(run["after"]))
        assert close(sigmas, run["sigmas"])
        x = torch.tensor(run["x"], dtype=torch.float32)
        state = sampling.SamplerState()
        # The noise of each step but the last, for the samplers that add some.
        assert len(run["noise"]) == (len(run["after"]) - 1 if run["sampler"] in sampling.NOISY else 0)
        for index, (denoised, after) in enumerate(zip(run["denoised"], run["after"], strict=True)):
            noise = torch.tensor(run["noise"][index], dtype=torch.float32) if index < len(run["noise"]) else None
            x = sampling.step(run["sampler"], x, torch.tensor(denoised, dtype=torch.float32),
                              float(sigmas[index]), float(sigmas[index + 1]), state, noise)
            assert close(x.numpy(), after), (run["sampler"], run["schedule"], index)
