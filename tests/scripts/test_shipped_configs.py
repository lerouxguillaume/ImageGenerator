"""The model descriptions shipped with the app (scripts/shipped_configs.py, scripts/hf_configs/)."""
import json
import os
import shutil
import struct
import tempfile
import unittest

import graphs  # noqa: F401  (puts scripts/ on the path)
import shipped_configs as sc

# The repositories diffusers names for the checkpoints the app imports
# (DIFFUSERS_DEFAULT_PIPELINE_PATHS: v1, xl_base, controlnet, controlnet_xl_large,
# controlnet_xl_mid).
PIPELINES = ["stable-diffusion-v1-5/stable-diffusion-v1-5",
             "stabilityai/stable-diffusion-xl-base-1.0"]
CONTROLNETS = ["lllyasviel/control_v11p_sd15_canny",
               "diffusers/controlnet-canny-sdxl-1.0",
               "diffusers/controlnet-canny-sdxl-1.0-mid"]


def read_json(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return json.load(f)


class FolderFor(unittest.TestCase):
    def test_every_family_the_app_imports_is_shipped(self):
        for repo in PIPELINES + CONTROLNETS:
            folder = sc.folder_for(repo)
            self.assertIsNotNone(folder, repo)
            self.assertTrue(os.path.isdir(folder), repo)

    def test_a_repository_that_is_not_shipped(self):
        self.assertIsNone(sc.folder_for("stabilityai/stable-diffusion-xl-refiner-1.0"))

    def test_an_id_that_is_not_owner_and_name(self):
        for repo in ["", "name-only", "a/b/c", "../hf_configs"]:
            self.assertIsNone(sc.folder_for(repo), repo)

    def test_no_folder_that_no_family_uses(self):
        expected = {repo.replace("/", "--") for repo in PIPELINES + CONTROLNETS}
        self.assertEqual(set(os.listdir(sc.CONFIGS_DIR)), expected)


class ShippedFiles(unittest.TestCase):
    def test_a_pipeline_has_a_folder_for_each_component_it_names(self):
        for repo in PIPELINES:
            folder = sc.folder_for(repo)
            index = read_json(folder, "model_index.json")
            for name, value in index.items():
                # The safety checker is never loaded from a single file, and its
                # description is not shipped.
                if name.startswith("_") or not isinstance(value, list) or name == "safety_checker":
                    continue
                files = os.listdir(os.path.join(folder, name))
                self.assertTrue(files, f"{repo}: {name}")

    def test_a_tokenizer_has_its_vocabulary(self):
        for repo, names in [(PIPELINES[0], ["tokenizer"]),
                            (PIPELINES[1], ["tokenizer", "tokenizer_2"])]:
            for name in names:
                folder = os.path.join(sc.folder_for(repo), name)
                self.assertGreater(len(read_json(folder, "vocab.json")), 40000)
                self.assertGreater(os.path.getsize(os.path.join(folder, "merges.txt")), 100000)

    def test_a_controlnet_has_its_config(self):
        for repo in CONTROLNETS:
            config = read_json(sc.folder_for(repo), "config.json")
            self.assertEqual(config["_class_name"], "ControlNetModel")

    def test_nothing_is_missing_from_a_shipped_folder(self):
        for repo in PIPELINES + CONTROLNETS:
            self.assertEqual(sc.missing_files(sc.folder_for(repo)), [], repo)

    def test_a_folder_that_lost_its_config_files(self):
        # What QA pass 35 ran on: a deploy that dropped every config.json.
        with tempfile.TemporaryDirectory() as tmp:
            for repo in PIPELINES + CONTROLNETS:
                copy = os.path.join(tmp, repo.replace("/", "--"))
                shutil.copytree(sc.folder_for(repo), copy,
                                ignore=shutil.ignore_patterns("config.json"))
            self.assertEqual(
                sc.missing_files(os.path.join(tmp, PIPELINES[0].replace("/", "--"))),
                [os.path.join("text_encoder", "config.json"), os.path.join("unet", "config.json"),
                 os.path.join("vae", "config.json")])
            self.assertEqual(
                sc.missing_files(os.path.join(tmp, PIPELINES[1].replace("/", "--"))),
                [os.path.join(n, "config.json")
                 for n in ("text_encoder", "text_encoder_2", "unet", "vae")])
            for repo in CONTROLNETS:
                self.assertEqual(
                    sc.missing_files(os.path.join(tmp, repo.replace("/", "--"))), ["config.json"])

    def test_no_weights(self):
        for root, _, files in os.walk(sc.CONFIGS_DIR):
            for name in files:
                self.assertIn(os.path.splitext(name)[1], (".json", ".txt"), name)
                self.assertLess(os.path.getsize(os.path.join(root, name)), 2 * 1024 * 1024, name)


class HeaderCheckpoint(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "model.safetensors")

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, header: dict, data: bytes = b""):
        raw = json.dumps(header).encode("utf-8")
        with open(self.path, "wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw + data)

    def test_names_and_shapes_without_the_weights(self):
        self.write({
            "__metadata__": {"format": "pt"},
            "a.weight": {"dtype": "F16", "shape": [320, 9, 3, 3], "data_offsets": [0, 8]},
            "b.bias": {"dtype": "F32", "shape": [1024], "data_offsets": [8, 16]},
        }, b"\0" * 16)
        checkpoint = sc.header_checkpoint(self.path)
        self.assertEqual(set(checkpoint), {"a.weight", "b.bias"})
        self.assertIn("a.weight", checkpoint)
        self.assertEqual(checkpoint["a.weight"].shape[1], 9)
        self.assertEqual(checkpoint["b.bias"].shape[-1], 1024)
        self.assertIsNone(checkpoint.get("c"))

    def test_a_file_too_short_for_a_header(self):
        with open(self.path, "wb") as f:
            f.write(b"abc")
        with self.assertRaises(ValueError):
            sc.header_checkpoint(self.path)

    def test_a_header_size_no_model_has(self):
        with open(self.path, "wb") as f:
            f.write(struct.pack("<Q", 1 << 40) + b"{}")
        with self.assertRaises(ValueError):
            sc.header_checkpoint(self.path)

    def test_a_header_that_is_not_json(self):
        with open(self.path, "wb") as f:
            f.write(struct.pack("<Q", 4) + b"\x80PK\x03")
        with self.assertRaises(ValueError):
            sc.header_checkpoint(self.path)


if __name__ == "__main__":
    unittest.main()
