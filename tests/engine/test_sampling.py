"""The ported schedule and sampler (engine/sampling.py). Their parity with the
C++ ones on fixed inputs comes with the other samplers (roadmap_engine.md,
step 4); here, what the port must hold by itself."""
import math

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


def test_what_is_not_ported_yet_is_refused_by_name():
    with pytest.raises(BadInput, match="euler_a"):
        sampling.check_names("euler_a", "karras")
    with pytest.raises(BadInput, match="sgm_uniform"):
        sampling.check_names("dpmpp_2m", "sgm_uniform")
    sampling.check_names("dpmpp_2m", "karras")
