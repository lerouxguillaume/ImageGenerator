"""The upscaler in the engine, on a toy upscaler: an image enlarged tile by
tile, the blend at the tiles' edges, what is refused, a stop."""
import os

import pytest
import toy
import torch

from engine import upscale


@pytest.fixture(scope="module")
def upscaler(tmp_path_factory):
    return toy.make_upscaler(str(tmp_path_factory.mktemp("upscalers") / "toy_x2.safetensors"))


def pixels(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def test_the_blend_of_a_tile():
    ramp = torch.tensor([0.25, 0.5, 0.75])
    # The app's upscale::blendWeights, case for case (tests/domain/engine_tests.cpp has the same).
    assert upscale.weights(8, ramp, True, False).tolist() == [0.25, 0.5, 0.75, 1, 1, 1, 1, 1]
    assert upscale.weights(8, ramp, False, True).tolist() == [1, 1, 1, 1, 1, 0.75, 0.5, 0.25]
    assert upscale.weights(8, ramp, True, True).tolist() == [0.25, 0.5, 0.75, 1, 1, 0.75, 0.5, 0.25]
    assert upscale.weights(8, ramp, False, False).tolist() == [1] * 8
    assert upscale.weights(5, torch.tensor([]), True, True).tolist() == [1] * 5


def test_an_image_is_enlarged_tile_by_tile(engine, ids, upscaler, tmp_path):
    request = toy.upscale(ids(), upscaler, str(tmp_path))
    answer = engine.request(request)
    # 40 x 24 in tiles of 16 that share 4: 3 across, 2 down.
    assert [(m["tile"], m["tiles"]) for m in answer if m["type"] == "tile"] == [(n, 6) for n in range(1, 7)]
    image = next(m for m in answer if m["type"] == "image")
    assert (image["path"], image["width"], image["height"]) == (request["output"], 80, 48)
    assert os.path.getsize(request["output"]) == 80 * 48 * 3 and not os.path.exists(request["output"] + ".tmp")
    assert answer[-1] == {"type": "done", "id": request["id"], "stopped": False, "images": 1, "skipped": 0}
    first = pixels(request["output"])

    def made(**changes) -> bytes:
        again = toy.upscale(ids(), upscaler, str(tmp_path), **changes)
        assert engine.request(again)[-1].get("images") == 1
        return pixels(again["output"])

    assert made() == first
    assert made(seed=2) != first                 # the image counts
    assert made(on_cpu=True) == first            # the engine is on the processor already
    # Another cut of the same image is nearly the same image: the tiles meet
    # under the blend, and none is left out or laid twice at full weight.
    other = made(tile=24, overlap=8)
    a = torch.frombuffer(bytearray(first), dtype=torch.uint8).float()
    b = torch.frombuffer(bytearray(other), dtype=torch.uint8).float()
    assert other != first and (a - b).abs().mean() < 4.0
    # An image smaller than a tile is one tile.
    small = toy.upscale(ids(), upscaler, str(tmp_path), width=10, height=6)
    answer = engine.request(small)
    assert [m["tiles"] for m in answer if m["type"] == "tile"] == [1]
    assert os.path.getsize(small["output"]) == 20 * 12 * 3


def test_the_loaded_model_stays(engine, ids, upscaler, toy_sd15, tmp_path):
    assert engine.request(toy.job(ids(), toy_sd15, str(tmp_path)))[-1]["images"] == 1
    assert engine.request(toy.upscale(ids(), upscaler, str(tmp_path)))[-1]["images"] == 1
    after = engine.request(toy.job(ids(), toy_sd15, str(tmp_path)))
    assert "loading_model" not in [m.get("stage") for m in after] and after[-1]["images"] == 1


def test_what_is_refused(engine, ids, upscaler, toy_sd15, tmp_path):
    def failed(part: str, model: str = upscaler, **changes) -> None:
        answer = engine.request(toy.upscale(ids(), model, str(tmp_path), **changes))[-1]
        assert answer["type"] == "failed" and answer["kind"] == "bad_input" and part in answer["message"], answer

    # No pickle is ever opened: a file of another kind is refused by its name.
    pth = tmp_path / "old.pth"
    pth.write_bytes(b"not read")
    failed("not a .safetensors file", model=str(pth))
    failed("could not be read", model=str(tmp_path / "none.safetensors"))
    # A safetensors file that is no upscaler: a part of the toy image model.
    failed("not of a kind this version knows",
           model=os.path.join(toy_sd15, "vae", "diffusion_pytorch_model.safetensors"))
    # The app took it for another scale: its ramp and its sizes would be wrong.
    failed("enlarges 2 times and its description says 4: write \"scale\": 2 in toy_x2.json", scale=4)
    request = toy.upscale(ids(), upscaler, str(tmp_path))
    toy.write_source(request["input"], 20, 24, 1)
    answer = engine.request(request)[-1]
    assert answer["kind"] == "bad_input" and "1440 bytes, not the 2880" in answer["message"]
    assert not os.path.exists(request["output"])
    # And the engine goes on.
    assert engine.request(toy.upscale(ids(), upscaler, str(tmp_path)))[-1]["images"] == 1


def test_a_cancel_stops_between_two_tiles(engine, ids, upscaler, tmp_path):
    request = toy.upscale(ids(), upscaler, str(tmp_path), width=1200, height=1200, tile=16, overlap=0)
    engine.send(request)
    engine.until("tile")
    engine.send({"type": "cancel", "id": request["id"]})
    seen = engine.until("done", timeout=30)
    assert seen[-1] == {"type": "done", "id": request["id"], "stopped": True}
    assert not os.path.exists(request["output"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
