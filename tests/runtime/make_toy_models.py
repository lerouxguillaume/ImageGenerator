"""Makes the toy models of the runtime tests (tests/runtime/models/).

A toy model has the files, the inputs and the outputs the app's loader and
pipeline ask of an SD 1.5 export, and almost no weights: a few kB, a run in
milliseconds on the CPU. Its images mean nothing; what they prove is the path a
run takes through the real loader, cache, text encoding, denoising and decode.

The files are checked in, so the tests need no Python. Run this again only to
change a toy model, with a Python that has onnx and numpy (the import
environment's):

    python tests/runtime/make_toy_models.py
"""
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT_DIM = 8      # the width of the text embedding (768 on the real SD 1.5)
OPSET = 17


def _save(graph, path):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                              producer_name="image_generator tests")
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save_model(model, path)


def _const(name, array):
    return numpy_helper.from_array(np.asarray(array), name)


def text_encoder(path):
    """Token ids (1, 77) -> (1, 77, TEXT_DIM): sin(id * frequency), so that
    each token, and so each prompt, gives its own embedding."""
    freq = _const("freq", (np.arange(1, TEXT_DIM + 1, dtype=np.float32) * 0.0137))
    nodes = [
        helper.make_node("Cast", ["input_ids"], ["ids_f"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["ids_f", "axis_last"], ["ids_3d"]),
        helper.make_node("Mul", ["ids_3d", "freq"], ["scaled"]),
        helper.make_node("Sin", ["scaled"], ["last_hidden_state"]),
    ]
    graph = helper.make_graph(
        nodes, "toy_text_encoder",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 77])],
        [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, [1, 77, TEXT_DIM])],
        initializer=[freq, _const("axis_last", np.array([2], dtype=np.int64))],
    )
    _save(graph, path)


def unet(path):
    """(sample, timestep, encoder_hidden_states) -> the noise estimate, the
    size of the sample: tanh(conv(sample) + mean(text) + timestep / 1000).
    Every input changes the output. The text input is declared 77 long under
    the name the exports give it, as the app's loader expects to find it."""
    rng = np.random.default_rng(0)
    weight = _const("conv_w", rng.normal(0.0, 0.15, (4, 4, 3, 3)).astype(np.float32))
    bias = _const("conv_b", rng.normal(0.0, 0.05, (4,)).astype(np.float32))
    nodes = [
        helper.make_node("Conv", ["sample", "conv_w", "conv_b"], ["conv"], pads=[1, 1, 1, 1]),
        helper.make_node("ReduceMean", ["encoder_hidden_states"], ["text_mean"], axes=[1, 2], keepdims=1),
        helper.make_node("Unsqueeze", ["text_mean", "axis_3"], ["text_4d"]),
        helper.make_node("Mul", ["timestep", "per_mille"], ["t_scaled"]),
        helper.make_node("Unsqueeze", ["t_scaled", "axes_123"], ["t_4d"]),
        helper.make_node("Add", ["conv", "text_4d"], ["with_text"]),
        helper.make_node("Add", ["with_text", "t_4d"], ["summed"]),
        helper.make_node("Tanh", ["summed"], ["out_sample"]),
    ]
    graph = helper.make_graph(
        nodes, "toy_unet",
        [helper.make_tensor_value_info("sample", TensorProto.FLOAT, ["batch", 4, "height", "width"]),
         helper.make_tensor_value_info("timestep", TensorProto.FLOAT, ["batch"]),
         helper.make_tensor_value_info("encoder_hidden_states", TensorProto.FLOAT, ["batch", 77, TEXT_DIM])],
        [helper.make_tensor_value_info("out_sample", TensorProto.FLOAT, ["batch", 4, "height", "width"])],
        initializer=[weight, bias,
                     _const("axis_3", np.array([3], dtype=np.int64)),
                     _const("axes_123", np.array([1, 2, 3], dtype=np.int64)),
                     _const("per_mille", np.array(0.001, dtype=np.float32))],
    )
    _save(graph, path)


def vae_decoder(path):
    """A latent (1, 4, h, w) -> an image (1, 3, 8h, 8w) in [-1, 1]."""
    rng = np.random.default_rng(1)
    weight = _const("to_rgb_w", rng.normal(0.0, 0.4, (3, 4, 1, 1)).astype(np.float32))
    nodes = [
        helper.make_node("Conv", ["latent_sample", "to_rgb_w"], ["rgb"]),
        helper.make_node("Resize", ["rgb", "", "scales"], ["big"], mode="nearest"),
        helper.make_node("Tanh", ["big"], ["sample"]),
    ]
    graph = helper.make_graph(
        nodes, "toy_vae_decoder",
        [helper.make_tensor_value_info("latent_sample", TensorProto.FLOAT, ["batch", 4, "height", "width"])],
        [helper.make_tensor_value_info("sample", TensorProto.FLOAT, ["batch", 3, "height8", "width8"])],
        initializer=[weight, _const("scales", np.array([1, 1, 8, 8], dtype=np.float32))],
    )
    _save(graph, path)


def toy_sd15(folder):
    os.makedirs(folder, exist_ok=True)
    text_encoder(os.path.join(folder, "text_encoder.onnx"))
    unet(os.path.join(folder, "unet.onnx"))
    vae_decoder(os.path.join(folder, "vae_decoder.onnx"))
    with open(os.path.join(folder, "model.json"), "w", encoding="utf-8") as f:
        json.dump({"type": "sd15",
                   "capabilities": {"vae_encoder_available": False, "lora_compatible": False,
                                    "hires_capable": True, "pixel_hires_capable": False}},
                  f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    toy_sd15(os.path.join(HERE, "models", "toy_sd15"))
    print("toy models written under", os.path.join(HERE, "models"))
