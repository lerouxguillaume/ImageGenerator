"""Changes made to an exported graph (scripts/export_graph_fixes.py)."""
import os
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import graphs
import export_graph_fixes as gf


def save(model, path):
    graphs.save_single_data_file(model, path)


def nodes(path):
    return list(onnx.load_model(path, load_external_data=False).graph.node)


def cast_target(node):
    return next(a.i for a in node.attribute if a.name == "to")


def model_of(node_list, initializers=()):
    graph = helper.make_graph(
        node_list, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["batch", 4, "h", "w"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, None)],
        initializer=[numpy_helper.from_array(np.ones(2, dtype=np.float16), "keep")] + list(initializers),
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


class Fixes(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "unet.onnx")

    def tearDown(self):
        self._tmp.cleanup()


class ResizeFix(Fixes):
    def resize_model(self):
        scales = numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float16), "scales")
        return model_of([helper.make_node("Resize", ["x", "", "scales"], ["y"], name="/up/Resize", mode="nearest")],
                        [scales])

    def test_data_and_scales_go_through_float32(self):
        save(self.resize_model(), self.path)
        gf.fix_fp16_graph(self.path, fix_resize=True)
        got = nodes(self.path)
        self.assertEqual([n.op_type for n in got], ["Cast", "Cast", "Resize", "Cast"])
        cast_in, cast_scales, resize, cast_out = got
        self.assertEqual((cast_in.input[0], cast_target(cast_in)), ("x", TensorProto.FLOAT))
        self.assertEqual((cast_scales.input[0], cast_target(cast_scales)), ("scales", TensorProto.FLOAT))
        self.assertEqual(list(resize.input), [cast_in.output[0], "", cast_scales.output[0]])
        self.assertEqual((cast_out.input[0], cast_out.output[0], cast_target(cast_out)),
                         (resize.output[0], "y", TensorProto.FLOAT16))

    def test_a_second_pass_changes_nothing(self):
        save(self.resize_model(), self.path)
        gf.fix_fp16_graph(self.path, fix_resize=True)
        once = graphs.read_bytes(self.path)
        gf.fix_fp16_graph(self.path, fix_resize=True)
        self.assertEqual(once, graphs.read_bytes(self.path))

    def test_not_asked_not_done(self):
        save(self.resize_model(), self.path)
        before = graphs.read_bytes(self.path)
        gf.fix_fp16_graph(self.path)
        gf.fix_fp16_graph(self.path, fix_attention_sqrt_cast=True)
        self.assertEqual(before, graphs.read_bytes(self.path))


class SqrtCastFix(Fixes):
    def test_only_the_cast_after_a_sqrt_is_retargeted(self):
        model = model_of([
            helper.make_node("Sqrt", ["x"], ["s"], name="/sqrt"),
            helper.make_node("Cast", ["s"], ["s32"], name="/after_sqrt", to=TensorProto.FLOAT),
            helper.make_node("Cast", ["x"], ["x32"], name="/elsewhere", to=TensorProto.FLOAT),
            helper.make_node("Add", ["s32", "x32"], ["y"], name="/add"),
        ])
        save(model, self.path)
        gf.fix_fp16_graph(self.path, fix_attention_sqrt_cast=True)
        casts = {n.name: cast_target(n) for n in nodes(self.path) if n.op_type == "Cast"}
        self.assertEqual(casts, {"/after_sqrt": TensorProto.FLOAT16, "/elsewhere": TensorProto.FLOAT})


class ConstantsFix(Fixes):
    def test_float32_constants_become_float16(self):
        inline = numpy_helper.from_array(np.array([0.5, 2.0], dtype=np.float32), "inline32")
        model = model_of([
            helper.make_node("Constant", [], ["c_scalar"], name="/c1", value_float=1.5),
            helper.make_node("Constant", [], ["c_list"], name="/c2", value_floats=[1.0, 2.0]),
            helper.make_node("Constant", [], ["c_tensor"], name="/c3",
                             value=numpy_helper.from_array(np.array([3.0], dtype=np.float32))),
            helper.make_node("Constant", [], ["c_int"], name="/c4",
                             value=numpy_helper.from_array(np.array([7], dtype=np.int64))),
            helper.make_node("Mul", ["x", "c_scalar"], ["y"], name="/mul"),
        ])
        model.graph.initializer.append(inline)      # stays inline: appended after the save below
        onnx.save_model(model, self.path)
        open(self.path + ".data", "wb").close()
        gf.fix_fp16_graph(self.path, fix_constants=True)
        loaded = onnx.load(self.path)
        consts = {n.name: numpy_helper.to_array(n.attribute[0].t) for n in loaded.graph.node
                  if n.op_type == "Constant"}
        self.assertEqual([n.attribute[0].name for n in loaded.graph.node if n.op_type == "Constant"],
                         ["value"] * 4)
        self.assertEqual(consts["/c1"].dtype, np.float16)
        self.assertEqual(float(consts["/c1"]), 1.5)
        self.assertEqual((consts["/c2"].dtype, consts["/c2"].tolist()), (np.float16, [1.0, 2.0]))
        self.assertEqual((consts["/c3"].dtype, consts["/c3"].tolist()), (np.float16, [3.0]))
        self.assertEqual((consts["/c4"].dtype, consts["/c4"].tolist()), (np.int64, [7]))
        values = {t.name: numpy_helper.to_array(t) for t in loaded.graph.initializer}
        self.assertEqual((values["inline32"].dtype, values["inline32"].tolist()), (np.float16, [0.5, 2.0]))


class ConvertToFp16(Fixes):
    def test_graph_weights_inputs_and_outputs_become_float16(self):
        model = graphs.linear_model(np.float32, size=32)
        model.graph.node.insert(1, helper.make_node("Cast", ["xw"], ["xw_c"], name="/cast", to=TensorProto.FLOAT))
        model.graph.node[2].input[0] = "xw_c"
        save(model, self.path)
        self.assertEqual(os.path.getsize(self.path + ".data"), (32 * 32 + 32) * 4)
        gf.convert_graph_to_fp16(self.path)
        loaded = onnx.load(self.path)
        self.assertEqual(loaded.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT16)
        self.assertEqual(loaded.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT16)
        values = {t.name: numpy_helper.to_array(t) for t in loaded.graph.initializer}
        np.testing.assert_array_equal(values["w"], np.arange(32 * 32, dtype=np.float16).reshape(32, 32))
        np.testing.assert_array_equal(values["b"], np.arange(32, dtype=np.float16))
        self.assertEqual({v.dtype for v in values.values()}, {np.dtype(np.float16)})
        self.assertEqual([cast_target(n) for n in loaded.graph.node if n.op_type == "Cast"],
                         [TensorProto.FLOAT16])
        # The fp32 weight file is replaced, not appended to. (A tensor under
        # 1 KB, here `b`, is kept in the graph file by onnx.)
        self.assertEqual(os.path.getsize(self.path + ".data"), 32 * 32 * 2)
        self.assertEqual(set(os.listdir(self._tmp.name)), {"unet.onnx", "unet.onnx.data"})

if __name__ == "__main__":
    unittest.main()
