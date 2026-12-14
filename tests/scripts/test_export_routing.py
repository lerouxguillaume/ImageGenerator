"""Which exporter traces a component and what follows the trace
(scripts/export_trace.py, export_common.py, export_controlnet.py).

No model is traced and no forward runs: torch.onnx.export and the steps after
it are stand-ins. Skipped where torch is not installed."""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import graphs  # noqa: F401  (puts scripts/ on the path)

try:
    import torch
    import export_common as ec
    import export_trace as et
except ImportError:
    torch = None

try:
    import export_controlnet as ecn
except ImportError:
    ecn = None

BATCH_ONLY = {"x": {0: "batch"}, "y": {0: "batch"}}
SPATIAL = {"x": {0: "batch", 2: "height", 3: "width"}}


def writes_the_file(*args, **kwargs):
    """Stand-in for torch.onnx.export: onnx_export reads the file's size after it."""
    with open(args[2], "wb") as f:
        f.write(b"onnx")


class Dir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def path(self, name):
        return os.path.join(self.dir, name)

    def touch(self, name, content=b"x"):
        with open(self.path(name), "wb") as f:
            f.write(content)


@unittest.skipIf(torch is None, "torch is not installed")
class OnnxExport(Dir):
    def export(self, exporter, axes, side_effect=writes_the_file, **kwargs):
        with mock.patch.object(torch.onnx, "export", side_effect=side_effect) as traced:
            try:
                et.onnx_export(object(), "one input", self.path("m.onnx"), input_names=["x"],
                               output_names=["y"], dynamic_axes=axes, exporter=exporter, **kwargs)
            finally:
                self.calls = traced.call_args_list
        return self.calls[-1].kwargs

    def test_legacy_keeps_the_weights_out_of_the_inputs(self):
        # As graph inputs, ONNX Runtime warns once per weight and cannot fold them.
        kwargs = self.export("legacy", SPATIAL)
        self.assertIs(kwargs["dynamo"], False)
        self.assertIs(kwargs["keep_initializers_as_inputs"], False)
        self.assertEqual(kwargs["dynamic_axes"], SPATIAL)
        self.assertEqual(self.calls[-1].args[1], ("one input",))   # a lone input becomes a tuple

    def test_legacy_without_free_axes(self):
        self.assertEqual(self.export("legacy", None)["dynamic_axes"], {})

    def test_dynamo_with_a_free_batch(self):
        kwargs = self.export("dynamo", BATCH_ONLY)
        self.assertIs(kwargs["dynamo"], True)
        self.assertEqual(list(kwargs["dynamic_shapes"]), ["x"])   # the inputs only
        self.assertEqual(list(kwargs["dynamic_shapes"]["x"]), [0])
        self.assertNotIn("dynamic_axes", kwargs)

    def test_dynamo_fully_static(self):
        self.assertNotIn("dynamic_shapes", self.export("dynamo", None))

    def test_dynamo_refuses_a_free_height_or_width_before_tracing(self):
        with self.assertRaisesRegex(ValueError, "batch-only"):
            self.export("dynamo", SPATIAL)
        self.assertEqual(self.calls, [])

    def test_an_unknown_exporter_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown exporter"):
            self.export("fastest", None)
        self.assertEqual(self.calls, [])

    def test_dynamo_tries_again_without_constant_folding_on_a_type_error(self):
        # A torch whose new exporter does not take do_constant_folding.
        def first_refuses(*args, **kwargs):
            if "do_constant_folding" in kwargs:
                raise TypeError("unexpected keyword argument 'do_constant_folding'")
            writes_the_file(*args, **kwargs)
        kwargs = self.export("dynamo", BATCH_ONLY, side_effect=first_refuses, do_constant_folding=True)
        self.assertEqual(len(self.calls), 2)
        self.assertIs(self.calls[0].kwargs["do_constant_folding"], True)
        self.assertNotIn("do_constant_folding", kwargs)
        self.assertIs(kwargs["dynamo"], True)

    def test_a_dynamo_failure_does_not_fall_back_to_the_legacy_exporter(self):
        with self.assertRaisesRegex(RuntimeError, "unsupported operator"):
            self.export("dynamo", BATCH_ONLY, side_effect=RuntimeError("unsupported operator"))
        self.assertEqual(len(self.calls), 1)
        self.assertIs(self.calls[0].kwargs["dynamo"], True)


STEPS = ["cleanup_stale_component_files", "onnx_export", "consolidate_external_data",
         "convert_graph_to_fp16", "fix_fp16_graph", "simplify_with_onnxsim", "verify_export",
         "validate_with_ort", "_export_lora_weights", "free"]


@unittest.skipIf(torch is None, "torch is not installed")
class ExportComponent(Dir):
    def spec(self, **kwargs):
        return ec.ExportComponentSpec(step_name="1/1 UNet", component_name="unet", filename="unet.onnx",
                                      model=object(), dummy_inputs=("in",), input_names=["x"],
                                      output_names=["y"], **kwargs)

    def run_export(self, spec, failing=None):
        """Runs the export with every step a stand-in; returns the steps called, in order.
        self.after_marker: those called once the completion marker was there."""
        order = []
        self.after_marker = []
        marker = self.path(spec.filename) + ec.COMPLETE_SUFFIX

        def stand_in(name):
            def call(*args, **kwargs):
                order.append(name)
                if os.path.exists(marker):
                    self.after_marker.append(name)
                if name == failing:
                    raise ValueError("boom")
            return call

        patches = [mock.patch.object(ec, name, side_effect=stand_in(name)) for name in STEPS]
        self.mocks = {name: p.start() for name, p in zip(STEPS, patches, strict=True)}
        try:
            self.result = ec.export_component_to_dir(self.dir, spec)
        finally:
            for p in patches:
                p.stop()
        return order

    def complete(self, weights=False):
        for name in ["unet.onnx", "unet.onnx.data", "unet.onnx.complete"]:
            self.touch(name)
        if weights:
            self.touch("unet_weights.safetensors")

    def test_the_plain_order(self):
        order = self.run_export(self.spec())
        self.assertEqual(order, ["cleanup_stale_component_files", "onnx_export", "consolidate_external_data",
                                 "fix_fp16_graph", "cleanup_stale_component_files", "verify_export"])
        self.assertTrue(os.path.exists(self.path("unet.onnx.complete")))
        self.assertEqual(self.after_marker, [])
        self.assertEqual(self.result, ec.ExportedComponent("unet", "unet.onnx", False))

    def test_every_option_and_its_place(self):
        released = object()
        order = self.run_export(self.spec(convert_to_fp16=True, simplify=True, validate=True,
                                          export_lora_weights=True, release_after=(released,)))
        self.assertEqual(order, ["cleanup_stale_component_files", "onnx_export", "consolidate_external_data",
                                 "convert_graph_to_fp16", "fix_fp16_graph", "simplify_with_onnxsim",
                                 "cleanup_stale_component_files", "verify_export", "validate_with_ort",
                                 "_export_lora_weights", "free"])
        # The marker is the last thing written: a resume skips nothing half made.
        self.assertEqual(self.after_marker, ["free"])
        self.assertTrue(self.result.export_lora_weights)

    def test_what_the_spec_says_reaches_the_steps(self):
        self.run_export(self.spec(exporter="dynamo", dynamic_axes=BATCH_ONLY, fix_fp32_constants=True,
                                  fix_resize_fp16=True, convert_to_fp16=True, export_lora_weights=True))
        path = self.path("unet.onnx")
        traced = self.mocks["onnx_export"].call_args
        self.assertEqual(traced.args[2], path)
        self.assertEqual((traced.kwargs["exporter"], traced.kwargs["dynamic_axes"]), ("dynamo", BATCH_ONLY))
        self.assertEqual(self.mocks["fix_fp16_graph"].call_args.kwargs,
                         {"fix_constants": True, "fix_attention_sqrt_cast": False, "fix_resize": True})
        self.assertEqual(self.mocks["verify_export"].call_args.kwargs,
                         {"expected_inputs": ["x"], "expected_outputs": ["y"]})
        weights = self.mocks["_export_lora_weights"].call_args
        self.assertEqual(weights.args[1], self.path("unet_weights.safetensors"))
        self.assertEqual(weights.kwargs, {"half": True})   # traced in fp32, saved as the fp16 graph reads it

    def test_a_failed_step_leaves_no_marker_and_names_the_step(self):
        for failing in ["onnx_export", "verify_export", "_export_lora_weights"]:
            with self.subTest(failing=failing):
                with self.assertRaisesRegex(RuntimeError, r"Step '1/1 UNet' failed: boom"):
                    self.run_export(self.spec(export_lora_weights=True), failing=failing)
                self.assertFalse(os.path.exists(self.path("unet.onnx.complete")))

    def test_a_complete_component_is_skipped_on_a_resume(self):
        self.complete()
        released = object()
        order = self.run_export(self.spec(skip_if_complete=True, release_after=(released,)))
        self.assertEqual(order, ["free"])
        self.assertEqual(self.result, ec.ExportedComponent("unet", "unet.onnx", False))

    def test_a_complete_component_is_exported_again_without_a_resume(self):
        self.complete()
        self.assertIn("onnx_export", self.run_export(self.spec()))

    def test_what_makes_a_component_incomplete(self):
        cases = {"no marker": "unet.onnx.complete", "no graph": "unet.onnx", "no weights of the graph": "unet.onnx.data",
                 "no weights for the LoRAs": "unet_weights.safetensors"}
        for what, missing in cases.items():
            with self.subTest(what):
                self.complete(weights=True)
                os.remove(self.path(missing))
                order = self.run_export(self.spec(skip_if_complete=True, export_lora_weights=True))
                self.assertIn("onnx_export", order)

    def test_an_empty_file_is_not_a_complete_one(self):
        self.complete()
        self.touch("unet.onnx.data", b"")
        self.assertIn("onnx_export", self.run_export(self.spec(skip_if_complete=True)))

    def test_the_lora_weights_are_not_asked_of_a_component_without_them(self):
        self.complete()   # no unet_weights.safetensors
        self.assertEqual(self.run_export(self.spec(skip_if_complete=True)), [])


@unittest.skipIf(torch is None, "torch is not installed")
class ModelJson(Dir):
    def written(self, *args, **kwargs):
        ec.write_model_json(self.dir, *args, **kwargs)
        with open(self.path("model.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_the_type_alone(self):
        self.assertEqual(self.written("sd15"), {"type": "sd15"})

    def test_components_and_their_lora_weights(self):
        data = self.written("sdxl", [ec.ExportedComponent("unet", "unet.onnx", True),
                                     ec.ExportedComponent("vae_decoder", "vae_decoder.onnx")],
                            vae_scaling_factor=0.13025)
        self.assertEqual(data, {
            "type": "sdxl",
            "vae_scaling_factor": 0.13025,
            "components": {"unet": {"onnx": "unet.onnx", "weights": "unet_weights.safetensors"},
                           "vae_decoder": {"onnx": "vae_decoder.onnx"}},
        })


def config(cross_attention_dim, extra, channels, layers_per_block):
    return SimpleNamespace(cross_attention_dim=cross_attention_dim, addition_embed_type=extra,
                           block_out_channels=channels, layers_per_block=layers_per_block)


@unittest.skipIf(ecn is None, "torch or diffusers is not installed")
class ControlNetShape(Dir):
    SD15 = config(768, None, (320, 640, 1280, 1280), 2)
    SDXL = config(2048, "text_time", (320, 640, 1280), 2)

    def test_families(self):
        self.assertEqual(ecn.controlnet_family(self.SD15), "sd15")
        self.assertEqual(ecn.controlnet_family(self.SDXL), "sdxl")

    def test_another_family_is_refused(self):
        for other in [config(1024, None, (320, 640, 1280, 1280), 2),      # SD 2
                      config(768, "text_time", (320, 640, 1280, 1280), 2),
                      config(2048, None, (320, 640, 1280), 2)]:
            with self.assertRaisesRegex(RuntimeError, "neither for SD 1.5 nor for SDXL"):
                ecn.controlnet_family(other)

    def test_skip_connections(self):
        self.assertEqual(ecn.skip_connection_count(self.SD15), 12)
        self.assertEqual(ecn.skip_connection_count(self.SDXL), 9)
        # Layers given per block.
        self.assertEqual(ecn.skip_connection_count(config(2048, "text_time", (320, 640, 1280), [2, 2, 2])), 9)
        self.assertEqual(ecn.skip_connection_count(config(2048, "text_time", (320, 640, 1280), (1, 1, 1))), 6)

    def test_output_names_end_with_the_middle_block(self):
        names = ecn.output_names(3)
        self.assertEqual(names, ["down_block_residual_0", "down_block_residual_1", "down_block_residual_2",
                                 "mid_block_residual"])

    def test_free_axes(self):
        outputs = ecn.output_names(1)
        sd15 = ecn.dynamic_axes(outputs)
        self.assertEqual(sd15["control_image"], {0: "batch", 2: "image_height", 3: "image_width"})
        self.assertEqual(sd15["encoder_hidden_states"], {0: "batch", 1: "text_len"})
        self.assertNotIn("time_ids", sd15)
        # Each correction has its own size: one name per output.
        self.assertEqual(sd15["mid_block_residual"],
                         {0: "batch", 2: "mid_block_residual_height", 3: "mid_block_residual_width"})
        sdxl = ecn.dynamic_axes(outputs, sdxl=True)
        self.assertEqual((sdxl["text_embeds"], sdxl["time_ids"]), ({0: "batch"}, {0: "batch"}))

    def test_controlnet_json(self):
        ecn.write_controlnet_json(self.dir, "sdxl", 9)
        with open(self.path("controlnet.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f), {
                "kind": "controlnet", "type": "sdxl",
                "components": {"controlnet": {"onnx": "controlnet.onnx"}},
                "down_block_residuals": 9,
            })


if __name__ == "__main__":
    unittest.main()
