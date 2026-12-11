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
import struct

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT_DIM = 8      # the width of the text embedding (768 on the real SD 1.5)
OPSET = 17


def _save(graph, path, external=()):
    """`external`: the names of the initializers kept in <file>.data, as an
    export keeps its weights; the others stay in the graph file."""
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                              producer_name="image_generator tests")
    model.ir_version = 8
    onnx.checker.check_model(model)
    data = path + ".data"
    if os.path.exists(data):
        os.remove(data)   # onnx appends to a data file that is there
    for tensor in model.graph.initializer:
        if tensor.name in external:
            onnx.external_data_helper.set_external_data(tensor, location=os.path.basename(data))
    if external:
        onnx.external_data_helper.write_external_data_tensors(model, os.path.dirname(path))
        os.chmod(data, 0o644)
    onnx.save_model(model, path)


def _save_safetensors(path, tensors):
    """{name: float32 array} as a safetensors file."""
    header, blob = {}, b""
    for name, array in tensors.items():
        raw = np.asarray(array, dtype=np.float32).tobytes()
        header[name] = {"dtype": "F32", "shape": list(np.shape(array)),
                        "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + blob)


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


# The one linear layer of the toy UNet, under the name an export gives the
# first attention layer: a LoRA's key "lora_unet_down_blocks_0_attn1_to_q"
# matches it.
LINEAR_NAME = "down_blocks.0.attn1.to_q.weight"
LINEAR_LORA_KEY = "lora_unet_down_blocks_0_attn1_to_q"


def _linear_weight():
    return np.random.default_rng(2).normal(0.0, 0.3, (4, TEXT_DIM)).astype(np.float32)


def unet(path, nan=False, full=False):
    """(sample, timestep, encoder_hidden_states) -> the noise estimate, the
    size of the sample: tanh(conv(sample) + linear(mean of the text) +
    timestep / 1000). Every input changes the output. The text input is
    declared 77 long under the name the exports give it, as the app's loader
    expects to find it. The linear weight (out x in, as a LoRA patches it) is
    in unet.onnx.data and in the companion unet_weights.safetensors, as an
    export's linear weights are.
    `nan`: a UNet whose output is never a number (the log of a negative).
    `full`: a UNet that asks at each run for a tensor nothing can hold (2^46
    floats per sample, more than a process can address), so that the run fails
    with the runtime's allocation error, the one of a full card. The size is
    computed from the input's shape: nothing is asked for at the load."""
    rng = np.random.default_rng(0)
    weight = _const("conv_w", rng.normal(0.0, 0.15, (4, 4, 3, 3)).astype(np.float32))
    bias = _const("conv_b", rng.normal(0.0, 0.05, (4,)).astype(np.float32))
    linear = _const(LINEAR_NAME, _linear_weight())
    nodes = [
        helper.make_node("Conv", ["sample", "conv_w", "conv_b"], ["conv"], pads=[1, 1, 1, 1]),
        helper.make_node("ReduceMean", ["encoder_hidden_states"], ["text_mean"], axes=[1], keepdims=0),
        helper.make_node("Transpose", [LINEAR_NAME], ["linear_t"], perm=[1, 0]),
        helper.make_node("MatMul", ["text_mean", "linear_t"], ["text_feat"]),
        helper.make_node("Unsqueeze", ["text_feat", "axes_23"], ["text_4d"]),
        helper.make_node("Mul", ["timestep", "per_mille"], ["t_scaled"]),
        helper.make_node("Unsqueeze", ["t_scaled", "axes_123"], ["t_4d"]),
        helper.make_node("Add", ["conv", "text_4d"], ["with_text"]),
        helper.make_node("Add", ["with_text", "t_4d"], ["summed"]),
    ]
    if nan:
        nodes += [helper.make_node("Abs", ["summed"], ["positive"]),
                  helper.make_node("Sub", ["minus_one", "positive"], ["negative"]),
                  helper.make_node("Log", ["negative"], ["out_sample"])]
    elif full:
        nodes += [helper.make_node("Shape", ["sample"], ["batch_dim"], start=0, end=1),
                  helper.make_node("Mul", ["batch_dim", "too_many"], ["huge_shape"]),
                  helper.make_node("ConstantOfShape", ["huge_shape"], ["huge"]),
                  helper.make_node("ReduceSum", ["huge"], ["huge_sum"], keepdims=0),
                  helper.make_node("Add", ["summed", "huge_sum"], ["with_huge"]),
                  helper.make_node("Tanh", ["with_huge"], ["out_sample"])]
    else:
        nodes += [helper.make_node("Tanh", ["summed"], ["out_sample"])]
    graph = helper.make_graph(
        nodes, "toy_unet",
        [helper.make_tensor_value_info("sample", TensorProto.FLOAT, ["batch", 4, "height", "width"]),
         helper.make_tensor_value_info("timestep", TensorProto.FLOAT, ["batch"]),
         helper.make_tensor_value_info("encoder_hidden_states", TensorProto.FLOAT, ["batch", 77, TEXT_DIM])],
        [helper.make_tensor_value_info("out_sample", TensorProto.FLOAT, ["batch", 4, "height", "width"])],
        initializer=[weight, bias, linear,
                     _const("axes_23", np.array([2, 3], dtype=np.int64)),
                     _const("axes_123", np.array([1, 2, 3], dtype=np.int64)),
                     _const("per_mille", np.array(0.001, dtype=np.float32)),
                     _const("minus_one", np.array(-1.0, dtype=np.float32)),
                     *([_const("too_many", np.array([2 ** 46], dtype=np.int64))] if full else [])],
    )
    _save(graph, path, external=() if nan or full else (LINEAR_NAME,))


def toy_lora(path):
    """A LoRA of one layer, rank 2, for the toy UNet's linear weight."""
    rng = np.random.default_rng(3)
    _save_safetensors(path, {
        LINEAR_LORA_KEY + ".lora_down.weight": rng.normal(0.0, 0.8, (2, TEXT_DIM)),
        LINEAR_LORA_KEY + ".lora_up.weight": rng.normal(0.0, 0.8, (4, 2)),
        LINEAR_LORA_KEY + ".alpha": np.array(2.0),
    })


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


def vae_encoder(path):
    """An image (1, 3, H, W) -> (1, 8, H/8, W/8): the mean and the
    log-variance of a latent, four planes each."""
    rng = np.random.default_rng(4)
    weight = _const("to_latent_w", rng.normal(0.0, 0.5, (8, 3, 1, 1)).astype(np.float32))
    nodes = [
        helper.make_node("AveragePool", ["sample"], ["small"], kernel_shape=[8, 8], strides=[8, 8]),
        helper.make_node("Conv", ["small", "to_latent_w"], ["latent_parameters"]),
    ]
    graph = helper.make_graph(
        nodes, "toy_vae_encoder",
        [helper.make_tensor_value_info("sample", TensorProto.FLOAT, ["batch", 3, "height", "width"])],
        [helper.make_tensor_value_info("latent_parameters", TensorProto.FLOAT, ["batch", 8, "height8", "width8"])],
        initializer=[weight],
    )
    _save(graph, path)


def toy_sd15(folder):
    os.makedirs(folder, exist_ok=True)
    text_encoder(os.path.join(folder, "text_encoder.onnx"))
    unet(os.path.join(folder, "unet.onnx"))
    _save_safetensors(os.path.join(folder, "unet_weights.safetensors"), {LINEAR_NAME: _linear_weight()})
    vae_decoder(os.path.join(folder, "vae_decoder.onnx"))
    vae_encoder(os.path.join(folder, "vae_encoder.onnx"))
    with open(os.path.join(folder, "model.json"), "w", encoding="utf-8") as f:
        json.dump({"type": "sd15",
                   "capabilities": {"vae_encoder_available": True, "lora_compatible": True,
                                    "hires_capable": True, "pixel_hires_capable": True}},
                  f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    toy_sd15(os.path.join(HERE, "models", "toy_sd15"))
    # Beside the model: what a test puts in a copy of it, or gives to a run.
    unet(os.path.join(HERE, "models", "toy_unet_nan.onnx"), nan=True)
    unet(os.path.join(HERE, "models", "toy_unet_full.onnx"), full=True)
    toy_lora(os.path.join(HERE, "models", "toy_lora.safetensors"))
    print("toy models written under", os.path.join(HERE, "models"))
