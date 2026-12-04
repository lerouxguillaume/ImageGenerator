"""Tiny hand-made ONNX graphs for the script tests. No torch."""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))


def linear_model(dtype=np.float32, weights=("w", "b"), size=4):
    """y = x @ w + b, with `w` (size x size) and `b` (size) as named initializers."""
    elem = TensorProto.FLOAT if dtype == np.float32 else TensorProto.FLOAT16
    w = numpy_helper.from_array(np.arange(size * size, dtype=dtype).reshape(size, size), weights[0])
    b = numpy_helper.from_array(np.arange(size, dtype=dtype), weights[1])
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", weights[0]], ["xw"], name="/mm"),
         helper.make_node("Add", ["xw", weights[1]], ["y"], name="/add")],
        "linear",
        [helper.make_tensor_value_info("x", elem, ["batch", size])],
        [helper.make_tensor_value_info("y", elem, ["batch", size])],
        initializer=[w, b],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def save_inline(model, path):
    onnx.save_model(model, path)


def save_one_file_per_tensor(model, path):
    """The layout the legacy tracer leaves for a large model."""
    onnx.save_model(model, path, save_as_external_data=True,
                    all_tensors_to_one_file=False, size_threshold=0)


def save_single_data_file(model, path):
    onnx.save_model(model, path, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=os.path.basename(path) + ".data", size_threshold=0)


def load_values(path):
    """{initializer name: array}, external data read."""
    return {t.name: numpy_helper.to_array(t) for t in onnx.load(path).graph.initializer}


def image_input_model(height, width, name="latent"):
    """A graph whose only interest is the declared shape of its 4-D input."""
    graph = helper.make_graph(
        [helper.make_node("Identity", [name], ["out"])], "g",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", 4, height, width])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["batch", 4, height, width])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()
