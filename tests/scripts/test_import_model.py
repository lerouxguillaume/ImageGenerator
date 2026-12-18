"""The parts of scripts/import_model.py that need no conversion: architecture
detection, a ControlNet's output, the error line, the source record."""
import json
import os
import struct
import tempfile
import unittest

import graphs  # noqa: F401  (puts scripts/ on the path)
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
