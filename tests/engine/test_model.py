"""model.json as the engine reads it, and the pixels of a decoded image."""
import json
import os

import pytest
import torch

from engine import model, vae
from engine.convert import checkpoint
from engine.failures import ModelLoad


def write(folder, data) -> str:
    with open(os.path.join(folder, "model.json"), "w", encoding="utf-8") as f:
        json.dump(data, f)
    return str(folder)


def test_what_the_conversion_writes_is_read(tmp_path):
    for family, factor in (("sd15", 0.18215), ("sdxl", 0.13025)):
        info = model.read_info(write(tmp_path, checkpoint.model_json(family, factor)))
        assert info.family == family and info.vae_scaling_factor == factor
        assert list(info.parts) == [p.name for p in checkpoint.parts_of(family)]
        assert info.parts["unet"] == model.PartInfo("unet", "fp16", "fp16")
    assert model.MODEL_FORMAT == checkpoint.MODEL_FORMAT


def refused(tmp_path, data, part: str):
    with pytest.raises(ModelLoad, match=part):
        model.read_info(write(tmp_path, data))


def test_a_folder_that_is_not_a_model_of_this_format(tmp_path):
    with pytest.raises(ModelLoad, match="not an imported model"):
        model.read_info(str(tmp_path))
    refused(tmp_path, {"type": "sd15"}, "import its file again")          # an ONNX export
    refused(tmp_path, {"format": 1, "type": "sd15"}, "import its file again")
    good = checkpoint.model_json("sd15", 0.18215)
    refused(tmp_path, good | {"type": "flux"}, "family")
    refused(tmp_path, good | {"vae_scaling_factor": 0}, "scaling factor")
    refused(tmp_path, good | {"parts": {}}, "does not describe the part \"unet\"")
    outside = json.loads(json.dumps(good))
    outside["parts"]["vae"]["folder"] = "../vae"
    refused(tmp_path, outside, "not a folder's name")
    odd = json.loads(json.dumps(good))
    odd["parts"]["vae"]["run"] = "fp8"
    refused(tmp_path, odd, "precision")
    with open(os.path.join(tmp_path, "model.json"), "w", encoding="utf-8") as f:
        f.write("{")
    with pytest.raises(ModelLoad, match="cannot be read"):
        model.read_info(str(tmp_path))


def test_on_the_processor_every_part_runs_in_fp32():
    half = model.PartInfo("unet", "fp16", "fp16")
    assert model.run_dtype(half, torch.device("cpu")) == torch.float32
    assert model.run_dtype(half, torch.device("cuda")) == torch.float16
    assert model.run_dtype(model.PartInfo("vae", "fp32", "fp32"), torch.device("cuda")) == torch.float32


def test_the_same_folder_named_two_ways(tmp_path):
    loaded = model.Model(str(tmp_path), None, torch.device("cpu"), None, None, None, None)  # type: ignore[arg-type]
    assert model.is_loaded(loaded, os.path.join(str(tmp_path), "."))
    assert not model.is_loaded(loaded, str(tmp_path / "other"))
    assert not model.is_loaded(None, str(tmp_path))


def test_pixels_are_cut_not_rounded():
    # -1 is 0, 1 is 255, past them stays there; 0 is 127.5, cut to 127.
    image = torch.tensor([-2.0, -1.0, 0.0, 0.999, 1.0, 3.0]).reshape(1, 1, 1, 6).expand(1, 3, 1, 6)
    pixels = vae.to_bytes(image)
    assert pixels.shape == (1, 6, 3) and pixels.dtype.name == "uint8"
    assert pixels[0, :, 0].tolist() == [0, 0, 127, 254, 255, 255]
