"""The parts of scripts/import_model.py that need no export: architecture
detection, capability detection, the verifier's report."""
import json
import os
import struct
import tempfile
import unittest

import onnx

import graphs
import import_model as im


def write_safetensors_header(path, header):
    raw = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)


class Dir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def file(self, name):
        return os.path.join(self.dir, name)


class DetectArch(Dir):
    def arch_of(self, *keys):
        write_safetensors_header(self.file("m.safetensors"),
                                 {k: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for k in keys})
        return im.detect_arch(self.file("m.safetensors"))

    def test_families(self):
        self.assertEqual(self.arch_of("model.diffusion_model.input_blocks.0.0.weight"), "sd15")
        self.assertEqual(self.arch_of("cond_stage_model.transformer.x"), "sd15")
        self.assertEqual(self.arch_of("model.diffusion_model.x", "conditioner.embedders.1.model.y"), "sdxl")
        self.assertEqual(self.arch_of("lora_unet_down_blocks_0.alpha"), "unknown")

    def test_unreadable_files(self):
        self.assertEqual(im.detect_arch(self.file("absent.safetensors")), "unknown")
        with open(self.file("short"), "wb") as f:
            f.write(b"abc")
        self.assertEqual(im.detect_arch(self.file("short")), "unknown")
        with open(self.file("empty_header"), "wb") as f:
            f.write(struct.pack("<Q", 0))
        self.assertEqual(im.detect_arch(self.file("empty_header")), "unknown")


class DynamicSpatial(Dir):
    def probe(self, height, width, name="latent", ask="latent"):
        onnx.save_model(graphs.image_input_model(height, width, name), self.file("g.onnx"))
        return im._graph_has_dynamic_spatial(self.file("g.onnx"), ask)

    def test_free_height_and_width(self):
        self.assertIs(self.probe("height", "width"), True)

    def test_fixed_or_half_fixed_is_not_dynamic(self):
        self.assertIs(self.probe(64, 64), False)
        self.assertIs(self.probe("height", 64), False)

    def test_input_under_another_name(self):
        self.assertIs(self.probe("height", "width", name="image"), False)
        self.assertIs(self.probe("height", "width", name="image", ask="image"), True)

    def test_unreadable_graph_is_unknown_not_false(self):
        self.assertIsNone(im._graph_has_dynamic_spatial(self.file("absent.onnx")))
        with open(self.file("junk.onnx"), "wb") as f:
            f.write(b"\xff\xff\xff\xff not a graph")
        self.assertIsNone(im._graph_has_dynamic_spatial(self.file("junk.onnx")))


class HiresCapability(Dir):
    def export(self, unet, decoder, encoder=None):
        onnx.save_model(graphs.image_input_model(*unet), self.file("unet.onnx"))
        onnx.save_model(graphs.image_input_model(*decoder), self.file("vae_decoder.onnx"))
        if encoder:
            onnx.save_model(graphs.image_input_model(*encoder, name="image"), self.file("vae_encoder.onnx"))

    def test_needs_both_unet_and_decoder(self):
        self.export(("h", "w"), ("h", "w"))
        self.assertTrue(im._detect_hires_capable(self.dir, "sdxl"))
        self.export(("h", "w"), (128, 128))
        self.assertFalse(im._detect_hires_capable(self.dir, "sdxl"))

    def test_a_graph_that_cannot_be_read_means_not_capable(self):
        onnx.save_model(graphs.image_input_model("h", "w"), self.file("unet.onnx"))
        self.assertFalse(im._detect_hires_capable(self.dir, "sd15"))

    def test_pixel_mode_needs_a_dynamic_encoder(self):
        self.assertFalse(im._detect_pixel_hires_capable(self.dir))
        self.export(("h", "w"), ("h", "w"), encoder=(1024, 1024))
        self.assertFalse(im._detect_pixel_hires_capable(self.dir))
        self.export(("h", "w"), ("h", "w"), encoder=("h", "w"))
        self.assertTrue(im._detect_pixel_hires_capable(self.dir))


class LoraCompatibility(Dir):
    def export(self, component, companion_names):
        graphs.save_single_data_file(graphs.linear_model(), self.file(f"{component}.onnx"))
        shapes = {"w": [4, 4], "b": [4]}
        write_safetensors_header(
            self.file(f"{component}_weights.safetensors"),
            {"__metadata__": {"format": "pt"},
             **{name: {"dtype": "F32", "shape": shapes.get(name, [4]), "data_offsets": [0, 0]}
                for name in companion_names}})

    def test_overlap_counts_same_name_and_same_size(self):
        self.assertEqual(im.lora_overlap({"a": [2, 3], "b": [4], "c": [5]},
                                         {"a": [3, 2], "b": [5], "d": [5]}), (1, 3))
        self.assertFalse(im.lora_usable(0, 0))
        self.assertTrue(im.lora_usable(1, 2))
        self.assertFalse(im.lora_usable(1, 3))

    def test_safetensors_header_shapes(self):
        self.export("unet", ["w", "b"])
        self.assertEqual(im.read_safetensors_shapes(self.file("unet_weights.safetensors")),
                         {"w": [4, 4], "b": [4]})
        self.assertIsNone(im.read_safetensors_shapes(self.file("absent.safetensors")))

    def test_names_that_line_up(self):
        self.export("unet", ["w", "b"])
        self.export("text_encoder", ["w", "b"])
        self.assertTrue(im._detect_lora_compatible(self.dir, "sd15"))

    def test_renamed_unet_weights_turn_lora_off(self):
        self.export("unet", ["onnx::MatMul_1", "onnx::MatMul_2", "w"])
        self.export("text_encoder", ["w", "b"])
        self.assertFalse(im._detect_lora_compatible(self.dir, "sd15"))

    def test_renamed_text_encoder_weights_do_not(self):
        self.export("unet", ["w", "b"])
        self.export("text_encoder", ["onnx::MatMul_1", "onnx::MatMul_2", "w"])
        self.assertTrue(im._detect_lora_compatible(self.dir, "sd15"))

    def test_a_file_that_cannot_be_read_leaves_lora_on(self):
        self.assertTrue(im._detect_lora_compatible(self.dir, "sdxl"))


class ControlNetOutput(Dir):
    def write(self, description, files=("controlnet.onnx", "controlnet.onnx.data")):
        for name in files:
            open(self.file(name), "wb").close()
        if description is not None:
            with open(self.file("controlnet.json"), "w", encoding="utf-8") as f:
                json.dump(description, f)

    def test_a_complete_folder(self):
        self.write({"kind": "controlnet", "type": "sd15", "down_block_residuals": 12})
        im.validate_controlnet_output(self.dir)

    def test_missing_files_are_named(self):
        self.write({"kind": "controlnet", "down_block_residuals": 12}, files=("controlnet.onnx",))
        with self.assertRaisesRegex(RuntimeError, "controlnet.onnx.data"):
            im.validate_controlnet_output(self.dir)
        with self.assertRaisesRegex(RuntimeError, "controlnet.json"):
            im.validate_controlnet_output(tempfile.mkdtemp(dir=self.dir))

    def test_a_description_of_something_else(self):
        self.write({"type": "sd15"})
        with self.assertRaisesRegex(RuntimeError, "does not describe"):
            im.validate_controlnet_output(self.dir)


class VerifierReport(unittest.TestCase):
    def test_lines(self):
        self.assertEqual(im.parse_verify_line("VERIFY:ok:unet:ran in 3 s: fine"), ("unet", "ok"))
        self.assertEqual(im.parse_verify_line("VERIFY:warn:capability"), ("capability", "warn"))
        self.assertIsNone(im.parse_verify_line("PROGRESS:done"))
        self.assertIsNone(im.parse_verify_line("VERIFY:ok"))
        self.assertIsNone(im.parse_verify_line("VERIFY:ok::detail"))

    def test_summary_per_family(self):
        checks = {"text_encoder": "ok", "unet": "skip", "vae_decoder": "warn", "other": "ok"}
        self.assertEqual(im.summarize_verification(checks, "sd15"),
                         {"text_encoder": "ok", "unet": "skipped", "vae_decoder": "warn"})
        self.assertEqual(im.summarize_verification({"unet": "fail"}, "sdxl"),
                         {"text_encoder": "not_run", "text_encoder_2": "not_run",
                          "unet": "fail", "vae_decoder": "not_run"})


class ErrorLine(unittest.TestCase):
    """The app shows the ERROR: line alone: a message of several lines comes
    out on one (audit I2)."""

    def test_lines_joined(self):
        e = RuntimeError("export failed: unet\n  the trace stopped\n\nsee the log")
        self.assertEqual(im.error_line(e), "export failed: unet the trace stopped see the log")

    def test_one_line_kept(self):
        self.assertEqual(im.error_line(FileNotFoundError("no file x")), "no file x")

    def test_empty_gives_the_type(self):
        self.assertEqual(im.error_line(ImportError()), "ImportError")


class SourceRecord(Dir):
    """`import_source.json` of a command-line import: what the app's import
    dialog reads to recognise the file (ImportPlan.hpp, SourceFingerprint)."""

    def test_written_with_the_size_and_the_hash_of_the_file(self):
        source = os.path.join(self.dir, "model.safetensors")
        with open(source, "wb") as f:
            f.write(b"abc")
        out = os.path.join(self.dir, "out")
        os.makedirs(out)
        im.write_source_record(source, out)
        with open(os.path.join(out, "import_source.json"), encoding="utf-8") as f:
            record = json.load(f)
        # The published SHA-256 of "abc", as the app's own test has it.
        self.assertEqual(record["sha256"],
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        self.assertEqual(record["size"], 3)
        self.assertIsInstance(record["mtime"], int)
        self.assertEqual(record["path"], os.path.abspath(source))

    def test_a_record_that_is_there_is_left_as_it_is(self):
        # The app writes it before it starts the script.
        source = os.path.join(self.dir, "model.safetensors")
        with open(source, "wb") as f:
            f.write(b"abc")
        path = os.path.join(self.dir, "import_source.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"size": 3, "mtime": 7, "path": "from the app"}')
        im.write_source_record(source, self.dir)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"size": 3, "mtime": 7, "path": "from the app"})


if __name__ == "__main__":
    unittest.main()
