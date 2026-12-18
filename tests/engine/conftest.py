import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                       # toy, harness
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # engine

import harness  # noqa: E402
import toy  # noqa: E402


@pytest.fixture(scope="session")
def toy_sd15(tmp_path_factory):
    return toy.make(str(tmp_path_factory.mktemp("toy_sd15")), "sd15")


@pytest.fixture(scope="session")
def toy_sdxl(tmp_path_factory):
    return toy.make(str(tmp_path_factory.mktemp("toy_sdxl")), "sdxl")


@pytest.fixture(scope="session")
def toy_nan(tmp_path_factory):
    folder = toy.make(str(tmp_path_factory.mktemp("toy_nan")), "sd15")
    toy.poison_unet(folder)
    return folder


@pytest.fixture(scope="module")
def engine():
    """One engine for a module's tests, past its `ready`."""
    running = harness.Engine()
    ready = running.until(("ready", "fatal"), timeout=120)[-1]
    assert ready["type"] == "ready", running.log_text()
    running.ready = ready
    yield running
    assert running.close() == 0, running.log_text()


@pytest.fixture(scope="module")
def ids():
    """Request ids that go up, as the app's do."""
    counter = iter(range(1, 1_000_000))
    return lambda: next(counter)
