"""The files of one exported component (scripts/export_files.py)."""
import os
import tempfile
import unittest

import numpy as np
import onnx

import graphs
import export_files as ef


class Dir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.path = os.path.join(self.dir, "unet.onnx")

    def tearDown(self):
        self._tmp.cleanup()

    def touch(self, *names):
        for name in names:
            with open(os.path.join(self.dir, name), "w") as f:
                f.write("x")

    def files(self):
        return set(os.listdir(self.dir))


class CleanupStaleFiles(Dir):
    def test_after_an_export_keeps_graph_data_and_marker(self):
        self.touch("unet.onnx", "unet.onnx.data", "unet.onnx.complete", "unet.down.weight",
                   "unet_weights.safetensors", "vae_decoder.onnx", "vae_decoder.onnx.data")
        ef.cleanup_stale_component_files(self.path)
        self.assertEqual(self.files(), {"unet.onnx", "unet.onnx.data", "unet.onnx.complete",
                                        "unet_weights.safetensors", "vae_decoder.onnx",
                                        "vae_decoder.onnx.data"})

    def test_before_an_export_also_removes_data_and_marker(self):
        # save_model() appends to an existing data file: a stale one doubles it.
        self.touch("unet.onnx", "unet.onnx.data", "unet.onnx.complete", "vae_decoder.onnx.data")
        ef.cleanup_stale_component_files(self.path, fresh_export=True)
        self.assertEqual(self.files(), {"unet.onnx", "vae_decoder.onnx.data"})


class ConsolidateExternalData(Dir):
    def test_one_file_per_tensor_becomes_one_data_file(self):
        graphs.save_one_file_per_tensor(graphs.linear_model(), self.path)
        self.assertIn("w", self.files())
        before = graphs.load_values(self.path)
        ef.consolidate_external_data(self.path)
        self.assertEqual(self.files(), {"unet.onnx", "unet.onnx.data"})
        after = graphs.load_values(self.path)
        self.assertEqual(set(after), {"w", "b"})
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])
        model = onnx.load_model(self.path, load_external_data=False)
        for tensor in model.graph.initializer:
            info = {kv.key: kv.value for kv in tensor.external_data}
            self.assertEqual(info["location"], "unet.onnx.data")
            self.assertEqual(int(info["offset"]) % 8, 0)
        ef.check_external_data_layout(model, self.dir, "unet.onnx")

    def test_inline_model_gets_a_data_file(self):
        graphs.save_inline(graphs.linear_model(), self.path)
        self.touch("unet.onnx.data")          # a leftover must be replaced, not appended to
        ef.consolidate_external_data(self.path)
        self.assertEqual(self.files(), {"unet.onnx", "unet.onnx.data"})
        self.assertEqual(os.path.getsize(self.path + ".data"), 16 * 4 + 4 * 4)
        np.testing.assert_array_equal(graphs.load_values(self.path)["b"], np.arange(4, dtype=np.float32))

    def test_already_consolidated_is_left_alone(self):
        graphs.save_single_data_file(graphs.linear_model(), self.path)
        stamp = os.path.getmtime(self.path), os.path.getsize(self.path + ".data")
        ef.consolidate_external_data(self.path)
        self.assertEqual(stamp, (os.path.getmtime(self.path), os.path.getsize(self.path + ".data")))


class ExternalDataLayout(Dir):
    def model(self):
        graphs.save_single_data_file(graphs.linear_model(), self.path)
        return onnx.load_model(self.path, load_external_data=False)

    def set_info(self, tensor, key, value):
        for kv in tensor.external_data:
            if kv.key == key:
                kv.value = str(value)

    def test_sound_file_passes(self):
        ef.check_external_data_layout(self.model(), self.dir, "unet.onnx")

    def test_tensor_running_into_the_next_one_is_refused(self):
        # The onnx 1.21.0 defect on Windows: the next tensor starts one byte early.
        model = self.model()
        tensors = sorted(model.graph.initializer,
                         key=lambda t: int({kv.key: kv.value for kv in t.external_data}["offset"]))
        second_offset = int({kv.key: kv.value for kv in tensors[1].external_data}["offset"])
        self.set_info(tensors[1], "offset", second_offset - 1)
        with self.assertRaisesRegex(RuntimeError, "overlaps"):
            ef.check_external_data_layout(model, self.dir, "unet.onnx")

    def test_data_file_shorter_than_its_last_tensor_is_refused(self):
        model = self.model()
        with open(self.path + ".data", "r+b") as f:
            f.truncate(os.path.getsize(self.path + ".data") - 1)
        with self.assertRaisesRegex(RuntimeError, "damaged"):
            ef.check_external_data_layout(model, self.dir, "unet.onnx")


class VerifyExport(Dir):
    def test_sound_export_passes(self):
        graphs.save_single_data_file(graphs.linear_model(), self.path)
        ef.verify_export(self.path, expected_inputs=["x"], expected_outputs=["y"])

    def test_missing_graph_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "was not created"):
            ef.verify_export(self.path, expected_inputs=["x"], expected_outputs=["y"])

    def test_missing_data_file_is_refused(self):
        graphs.save_inline(graphs.linear_model(), self.path)
        with self.assertRaisesRegex(RuntimeError, "data was not created"):
            ef.verify_export(self.path, expected_inputs=["x"], expected_outputs=["y"])

    def test_wrong_input_or_output_name_is_refused(self):
        graphs.save_single_data_file(graphs.linear_model(), self.path)
        with self.assertRaisesRegex(RuntimeError, r"Missing inputs:\s+\['latent'\]"):
            ef.verify_export(self.path, expected_inputs=["latent"], expected_outputs=["y"])
        with self.assertRaisesRegex(RuntimeError, r"Missing outputs:\s+\['latent_out'\]"):
            ef.verify_export(self.path, expected_inputs=["x"], expected_outputs=["latent_out"])

    def test_graph_without_named_weights_is_refused(self):
        model = graphs.image_input_model(64, 64)
        graphs.save_inline(model, self.path)
        self.touch("unet.onnx.data")
        with self.assertRaisesRegex(RuntimeError, "0 named initializers"):
            ef.verify_export(self.path, expected_inputs=["latent"], expected_outputs=["out"])


if __name__ == "__main__":
    unittest.main()
