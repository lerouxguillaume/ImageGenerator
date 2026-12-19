"""The LoRAs of a run (engine/lora.py): the reading of a file and the change of
a weight against the app's own (lora_parity.json, which the domain tests hold
the C++ to and write: `domain_tests models lora --debug-write-parity`), then
the fuse and the model given back, on the toy models."""
import json
import os

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from engine import lora, model
from engine.failures import BadInput, Stopped
from engine.messages import Lora


# ── The same rules as the C++ ────────────────────────────────────────────────

def parity() -> dict:
    with open(os.path.join(os.path.dirname(__file__), "lora_parity.json"), encoding="utf-8") as f:
        return json.load(f)


def tensor(data: dict) -> torch.Tensor:
    return torch.tensor(data["values"], dtype=torch.float32).reshape(data["shape"])


def close(mine, theirs) -> bool:
    a, b = np.asarray(mine, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= 1e-5 * np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)))


def test_the_names_are_the_apps():
    cases = parity()["names"]
    assert len(cases) > 30
    for case in cases:
        assert lora.ldm_unet_name(case["ldm"]) == case["diffusers"], case["ldm"]


def test_a_file_is_read_as_the_app_reads_it():
    file = parity()["file"]
    parsed = lora.parse({key: tensor(data) for key, data in file["tensors"].items()})
    assert set(file["layers"]) == set(lora.COMPONENTS)
    for component in lora.COMPONENTS:
        mine = {name: {"parts": [p for p in ("down", "mid", "up") if getattr(layer, p) is not None],
                       "alpha": layer.alpha}
                for name, layer in parsed.layers[component].items()}
        theirs = file["layers"][component]
        assert set(mine) == set(theirs), component
        for name, layer in theirs.items():
            assert mine[name]["parts"] == layer["parts"], name
            assert close(mine[name]["alpha"], layer["alpha"]), name
        assert parsed.not_applied[component] == file["not_applied"][component]


def test_the_change_of_a_weight_is_the_apps():
    cases = parity()["changes"]
    assert sum(c["why_not"] is None for c in cases) >= 7 and sum(c["why_not"] is not None for c in cases) >= 7
    for case in cases:
        layer = lora.Layer(down=tensor(case["down"]), up=tensor(case["up"]),
                           mid=tensor(case["mid"]) if "mid" in case else None, alpha=case["alpha"])
        assert lora.why_not(layer) == case["why_not"], case["what"]
        if case["why_not"] is None:
            assert lora.delta_shape(layer) == (case["out"], case["rest"]), case["what"]
            change = lora.delta(layer, case["strength"])
            assert change.shape == (case["out"], case["rest"]) and change.dtype == torch.float32
            assert close(change.flatten().numpy(), case["delta"]), case["what"]
    assert lora.why_not(lora.Layer(down=torch.zeros(2, 3))) == "missing up or down"


def test_a_tensor_that_is_not_floats_is_passed_over():
    parsed = lora.parse({"lora_unet_conv_in.lora_down.weight": torch.zeros(2, 3, dtype=torch.long),
                         "lora_unet_conv_in.alpha": torch.tensor([4])})
    assert parsed.layers["unet"] == {}


# ── A model's layers by the names of a file ──────────────────────────────────

@pytest.fixture(scope="module")
def loaded(toy_sd15):
    return model.load(toy_sd15, torch.device("cpu"), lambda: None)


@pytest.fixture(scope="module")
def loaded_xl(toy_sdxl):
    return model.load(toy_sdxl, torch.device("cpu"), lambda: None)


ATTENTION = "down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q"
TEXT = "text_model_encoder_layers_0_self_attn_q_proj"


def test_the_models_layers_have_the_names_of_a_file(loaded, loaded_xl):
    unet = lora.weights_by_name("unet", loaded.unet)
    for name in (ATTENTION, "down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_out_0",
                 "down_blocks_1_attentions_0_transformer_blocks_0_ff_net_0_proj",
                 "down_blocks_1_attentions_0_proj_in", "down_blocks_0_resnets_0_conv1",
                 "down_blocks_0_resnets_0_time_emb_proj", "down_blocks_0_downsamplers_0_conv",
                 "up_blocks_0_upsamplers_0_conv", "mid_block_resnets_0_conv2", "conv_in"):
        assert name in unet, name
    assert unet[ATTENTION] is loaded.unet.down_blocks[1].attentions[0].transformer_blocks[0].attn1.to_q.weight
    # Only what a LoRA can change: no norm, no bias.
    assert all(w.ndim in (2, 4) for w in unet.values())
    # A text encoder's names begin with text_model_ in every file, whether or
    # not this transformers nests it; the two encoders have the same ones.
    for encoder in (loaded.text_encoder, loaded_xl.text_encoder, loaded_xl.text_encoder_2):
        names = lora.weights_by_name("text_encoder", encoder)
        assert TEXT in names and "text_model_encoder_layers_2_mlp_fc1" in names


# ── The fuse ─────────────────────────────────────────────────────────────────

def weights(m: model.Model) -> dict[str, torch.Tensor]:
    parts = {"unet": m.unet, "text_encoder": m.text_encoder, "text_encoder_2": m.text_encoder_2}
    return {f"{part}.{name}": value.detach().clone()
            for part, module in parts.items() if module is not None for name, value in module.state_dict().items()}


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def changed(a: dict, b: dict) -> set[str]:
    return {k for k in a if not torch.equal(a[k], b[k])}


def values(shape, seed: int, size: float = 0.05) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(seed).standard_normal(shape).astype("float32")) * size


def write_lora(path, layers: dict[str, tuple], dtype=torch.float32) -> str:
    """A LoRA file: for each layer by its whole name in the file, the shape of
    its weight, a rank and an alpha (None: no alpha)."""
    tensors = {}
    for index, (name, (shape, rank, alpha)) in enumerate(layers.items()):
        tensors[f"{name}.lora_down.weight"] = values((rank, *shape[1:]), 2 * index).to(dtype)
        tensors[f"{name}.lora_up.weight"] = values((shape[0], rank, *([1] * (len(shape) - 2))), 2 * index + 1).to(dtype)
        if alpha is not None:
            tensors[f"{name}.alpha"] = torch.tensor(float(alpha)).to(dtype)
    save_file(tensors, str(path))
    return str(path)


def shape_of(m: model.Model, component: str, name: str) -> tuple[int, ...]:
    return tuple(lora.weights_by_name(component, getattr(m, component))[name].shape)


def a_lora(path, m: model.Model, other: int = 0, **kwargs) -> str:
    """One that changes an attention, a 1x1 and a 3x3 convolution of the UNet
    and a layer of the text encoder. `other`: another LoRA of the same layers
    (its first layer of another rank, so of other values)."""
    layers = {f"lora_unet_{ATTENTION}": (shape_of(m, "unet", ATTENTION), 2 + other, 1),
              "lora_unet_down_blocks_1_attentions_0_proj_in":
                  (shape_of(m, "unet", "down_blocks_1_attentions_0_proj_in"), 2, None),
              "lora_unet_down_blocks_0_resnets_0_conv1": (shape_of(m, "unet", "down_blocks_0_resnets_0_conv1"), 2, 4),
              f"lora_te_{TEXT}": (shape_of(m, "text_encoder", TEXT), 2, 2)}
    return write_lora(path, layers, **kwargs)


def no_stop() -> None:
    pass


def test_a_lora_is_fused_and_the_model_given_back(loaded, tmp_path):
    before = weights(loaded)
    first = Lora(a_lora(tmp_path / "a.safetensors", loaded), 1.0)
    started = []
    assert lora.apply(loaded, (first,), no_stop, lambda: started.append(1)) is True and started == [1]
    fused = weights(loaded)
    assert sorted(name.split(".", 1)[0] + ":" + ".".join(name.split(".")[-3:]) for name in changed(before, fused)) == [
        "text_encoder:self_attn.q_proj.weight", "unet:0.conv1.weight", "unet:0.proj_in.weight",
        "unet:attn1.to_q.weight"]
    assert len(loaded.originals) == 4 and all(o.device.type == "cpu" for o in loaded.originals.values())
    # The weight is the original plus the change, summed in fp32 and narrowed once.
    parsed = lora.parse(load_file(first.path))
    target = lora.weights_by_name("unet", loaded.unet)[ATTENTION]
    original = loaded.originals[("unet", ATTENTION)]
    wanted = (original.float() + lora.delta(parsed.layers["unet"][ATTENTION], 1.0).reshape(original.shape)).to(target.dtype)
    assert torch.equal(target.detach(), wanted)
    # The same LoRAs again: nothing is touched, nothing is said.
    assert lora.apply(loaded, (first,), no_stop, lambda: started.append(2)) is False and started == [1]
    assert same(weights(loaded), fused)
    # None: the model of before, the same bytes, and nothing kept.
    assert lora.apply(loaded, (), no_stop) is True
    assert same(weights(loaded), before) and loaded.originals == {} and loaded.fused == ()
    assert lora.apply(loaded, (), no_stop) is False


def test_a_strength_and_several_loras(loaded, tmp_path):
    before = weights(loaded)
    first = a_lora(tmp_path / "a.safetensors", loaded)
    second = a_lora(tmp_path / "b.safetensors", loaded, other=1)

    def fused(*loras: Lora) -> dict:
        lora.apply(loaded, loras, no_stop)
        return weights(loaded)

    whole, half = fused(Lora(first, 1.0)), fused(Lora(first, 0.5))
    assert changed(whole, half) == changed(before, whole)
    # A strength of 0 is the plain model, bit for bit.
    assert same(fused(Lora(first, 0.0)), before)
    # Two LoRAs: neither one alone, and the same whatever came before (never
    # fused on top of what was there).
    both = fused(Lora(first, 1.0), Lora(second, 0.7))
    assert changed(both, whole) and changed(both, fused(Lora(second, 0.7)))
    assert same(fused(Lora(first, 1.0), Lora(second, 0.7)), both)
    fused(Lora(second, -1.0))
    assert same(fused(Lora(first, 1.0), Lora(second, 0.7)), both)
    assert same(fused(Lora(first, 1.0)), whole)
    assert same(fused(), before)


def test_a_file_written_again_is_another_lora(loaded, tmp_path):
    path = a_lora(tmp_path / "a.safetensors", loaded)
    lora.apply(loaded, (Lora(path, 1.0),), no_stop)
    first = weights(loaded)
    a_lora(path, loaded, other=1)
    os.utime(path, ns=(1, 1))
    assert lora.apply(loaded, (Lora(path, 1.0),), no_stop) is True
    assert changed(first, weights(loaded))
    lora.apply(loaded, (), no_stop)


def test_the_kept_texts_go_when_the_text_encoder_changes(loaded, tmp_path):
    unet_only = write_lora(tmp_path / "u.safetensors",
                           {f"lora_unet_{ATTENTION}": (shape_of(loaded, "unet", ATTENTION), 2, 1)})
    with_text = a_lora(tmp_path / "t.safetensors", loaded)
    loaded.texts["a text"] = "kept"
    lora.apply(loaded, (Lora(unet_only, 1.0),), no_stop)
    assert "a text" in loaded.texts              # the UNet's weights are not the text's
    lora.apply(loaded, (Lora(with_text, 1.0),), no_stop)
    assert not loaded.texts
    loaded.texts["a text"] = "kept"
    lora.apply(loaded, (), no_stop)
    assert not loaded.texts                      # given back: another text encoder again


def test_what_is_skipped_and_what_is_refused(loaded, tmp_path, capsys):
    before = weights(loaded)
    good = shape_of(loaded, "unet", ATTENTION)
    odd = write_lora(tmp_path / "odd.safetensors", {
        f"lora_unet_{ATTENTION}": (good, 2, 1),
        "lora_unet_no_such_layer": (good, 2, 1),                                   # unmatched
        "lora_unet_down_blocks_0_resnets_0_conv1": ((good[0] + 1, good[1]), 2, 1),  # another shape
        f"lora_te2_{TEXT}": (good, 2, 1)})                                         # no second encoder here
    lora.apply(loaded, (Lora(odd, 1.0),), no_stop)
    said = capsys.readouterr().out
    assert len(loaded.originals) == 1 and "1 unmatched unet layer(s)" in said and "shape mismatch" in said
    assert "which this model does not have" in said and "1 of 3 unet layer(s) taken" in said
    lora.apply(loaded, (), no_stop)

    # A file that is not there, and one that is not a LoRA file: the run is refused.
    with pytest.raises(BadInput, match="Could not read the LoRA file"):
        lora.apply(loaded, (Lora(str(tmp_path / "missing.safetensors"), 1.0),), no_stop)
    (tmp_path / "text.safetensors").write_text("this is not a safetensors file", encoding="utf-8")
    with pytest.raises(BadInput, match="The LoRA file text.safetensors could not be read"):
        lora.apply(loaded, (Lora(str(tmp_path / "text.safetensors"), 1.0),), no_stop)

    # A weight that is not numbers once fused: refused by the LoRA's name, and
    # the model given back whole, the weights fused before the bad one too.
    tensors = load_file(a_lora(tmp_path / "a.safetensors", loaded))
    tensors[f"lora_te_{TEXT}.lora_up.weight"][0, 0] = float("inf")
    save_file(tensors, str(tmp_path / "bad.safetensors"))
    with pytest.raises(BadInput, match=r"The LoRA bad\.safetensors gives values that are not numbers"):
        lora.apply(loaded, (Lora(str(tmp_path / "bad.safetensors"), 1.0),), no_stop)
    assert same(weights(loaded), before) and loaded.originals == {} and loaded.fused == ()


def test_a_stop_during_a_fuse_gives_the_model_back(loaded, tmp_path):
    before = weights(loaded)
    path = a_lora(tmp_path / "a.safetensors", loaded)
    calls = []

    def stop_at_the_third_weight() -> None:
        calls.append(1)
        if len(calls) == 4:      # one look per file, then one per weight
            raise Stopped()

    with pytest.raises(Stopped):
        lora.apply(loaded, (Lora(path, 1.0),), stop_at_the_third_weight)
    assert same(weights(loaded), before) and loaded.originals == {} and loaded.fused == ()
    # And the next run fuses it whole.
    assert lora.apply(loaded, (Lora(path, 1.0),), no_stop) is True and len(loaded.originals) == 4
    lora.apply(loaded, (), no_stop)


def test_an_sdxl_file(loaded_xl, tmp_path):
    """Its two text encoders apart, its tensors in bf16 as many files are."""
    before = weights(loaded_xl)
    layers = {
        # The toy has one layer per block, so no name of the original code fits
        # it as it fits a real SDXL: the translation is the parity cases'.
        f"lora_unet_{ATTENTION}": (shape_of(loaded_xl, "unet", ATTENTION), 2, 1),
        f"lora_te1_{TEXT}": (shape_of(loaded_xl, "text_encoder", TEXT), 2, 1),
        f"lora_te2_{TEXT}": (shape_of(loaded_xl, "text_encoder_2", TEXT), 2, 1)}
    path = write_lora(tmp_path / "xl.safetensors", layers, dtype=torch.bfloat16)
    lora.apply(loaded_xl, (Lora(path, 1.0),), no_stop)
    assert {component for component, _ in loaded_xl.originals} == set(lora.COMPONENTS)
    assert len(changed(before, weights(loaded_xl))) == 3
    lora.apply(loaded_xl, (), no_stop)
    assert same(weights(loaded_xl), before)


def test_a_convolution_in_three_parts(loaded, tmp_path):
    name = "down_blocks_0_resnets_0_conv1"
    out, into, kh, kw = shape_of(loaded, "unet", name)
    tensors = {f"lora_unet_{name}.lora_down.weight": values((3, into, 1, 1), 1),
               f"lora_unet_{name}.lora_mid.weight": values((2, 3, kh, kw), 2),
               f"lora_unet_{name}.lora_up.weight": values((out, 2, 1, 1), 3)}
    path = str(tmp_path / "tucker.safetensors")
    save_file(tensors, path)
    before = weights(loaded)
    lora.apply(loaded, (Lora(path, 1.0),), no_stop)
    assert changed(before, weights(loaded)) == {"unet.down_blocks.0.resnets.0.conv1.weight"}
    lora.apply(loaded, (), no_stop)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
