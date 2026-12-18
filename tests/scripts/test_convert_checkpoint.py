"""The rules of scripts/convert_checkpoint.py that need no torch: the parts of
a family and their precision, model.json, what a saved part must hold, when a
part's folder counts as done."""
import json
import os
import struct
import tempfile
import unittest

import graphs  # noqa: F401  (puts scripts/ on the path)
import convert_checkpoint as cc


def write_safetensors(path, tensors, metadata=None):
    """A header only: {name: shape}. The readers under test read nothing else."""
    header = {name: {"dtype": "F16", "shape": list(shape), "data_offsets": [0, 0]}
              for name, shape in tensors.items()}
    if metadata is not None:
        header["__metadata__"] = metadata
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

    def path(self, *names):
        return os.path.join(self.dir, *names)


class Parts(unittest.TestCase):
    def test_the_parts_of_each_family(self):
        self.assertEqual([p.name for p in cc.parts_of("sd15")], ["unet", "vae", "text_encoder"])
        self.assertEqual([p.name for p in cc.parts_of("sdxl")],
                         ["unet", "vae", "text_encoder", "text_encoder_2"])
        with self.assertRaisesRegex(RuntimeError, "flux"):
            cc.parts_of("flux")

    def test_only_the_unet_is_stored_in_half_precision(self):
        for arch in ("sd15", "sdxl"):
            stored = {p.name: p.stored for p in cc.parts_of(arch)}
            self.assertEqual(stored.pop("unet"), "fp16")
            self.assertEqual(set(stored.values()), {"fp32"})

    def test_a_part_runs_in_fp16_only_when_its_file_allows_any(self):
        # A part stored in fp16 cannot be run in fp32 with what fp32 held.
        for arch in ("sd15", "sdxl"):
            for p in cc.parts_of(arch):
                self.assertIn(p.run, ("fp16", "fp32"))
                if p.stored == "fp16":
                    self.assertEqual(p.run, "fp16")

    def test_the_tensors_of_a_part(self):
        names = ["model.diffusion_model.a", "first_stage_model.b", "cond_stage_model.c",
                 "conditioner.embedders.0.d", "conditioner.embedders.1.e", "model_ema.f"]
        sdxl = {p.name: cc.keys_of(p, names) for p in cc.parts_of("sdxl")}
        self.assertEqual(sdxl, {"unet": ["model.diffusion_model.a"], "vae": ["first_stage_model.b"],
                                "text_encoder": ["conditioner.embedders.0.d"],
                                "text_encoder_2": ["conditioner.embedders.1.e"]})
        sd15 = {p.name: cc.keys_of(p, names) for p in cc.parts_of("sd15")}
        self.assertEqual(sd15["text_encoder"], ["cond_stage_model.c"])


class ModelJson(Dir):
    def test_what_it_holds(self):
        data = cc.model_json("sdxl", 0.13025)
        self.assertEqual(data["format"], cc.MODEL_FORMAT)
        self.assertEqual(data["type"], "sdxl")
        self.assertEqual(data["vae_scaling_factor"], 0.13025)
        self.assertEqual(list(data["parts"]), ["unet", "vae", "text_encoder", "text_encoder_2"])
        self.assertEqual(data["parts"]["unet"], {"folder": "unet", "stored": "fp16", "run": "fp16"})
        self.assertEqual(data["parts"]["vae"], {"folder": "vae", "stored": "fp32", "run": "fp16"})
        self.assertTrue(all(data["capabilities"].values()))
        self.assertEqual(set(data["capabilities"]),
                         {"vae_encoder_available", "lora_compatible", "hires_capable", "pixel_hires_capable"})

    def test_written_with_the_factor_of_the_saved_vae(self):
        os.makedirs(self.path("vae"))
        with open(self.path("vae", "config.json"), "w", encoding="utf-8") as f:
            json.dump({"scaling_factor": 0.18215}, f)
        cc.write_model_json(self.dir, "sd15")
        with open(self.path("model.json"), encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["vae_scaling_factor"], 0.18215)
        self.assertEqual(data["format"], 2)
        self.assertFalse(os.path.exists(self.path("model.json.tmp")))

    def test_not_written_without_a_vae(self):
        with self.assertRaises(OSError):
            cc.write_model_json(self.dir, "sd15")
        self.assertFalse(os.path.exists(self.path("model.json")))


class SavedPart(Dir):
    def test_shapes_over_every_file_of_the_folder(self):
        write_safetensors(self.path("a-00001.safetensors"), {"w": (2, 3)}, metadata={"format": "pt"})
        write_safetensors(self.path("a-00002.safetensors"), {"b": (3,)})
        with open(self.path("config.json"), "w", encoding="utf-8") as f:
            f.write("{}")
        self.assertEqual(cc.saved_shapes(self.dir), {"w": (2, 3), "b": (3,)})

    def test_a_file_that_is_not_one(self):
        with open(self.path("x.safetensors"), "wb") as f:
            f.write(b"abc")
        with self.assertRaises(ValueError):
            cc.saved_shapes(self.dir)

    def test_the_same_is_no_difference(self):
        built = {"w": (2, 3), "b": (3,)}
        self.assertEqual(cc.saved_differs(built, dict(built)), "")
        self.assertEqual(cc.saved_differs(built, {"w": [2, 3], "b": [3]}), "")

    def test_each_difference_is_said(self):
        built = {"w": (2, 3), "b": (3,), "c": (1,)}
        why = cc.saved_differs(built, {"w": (3, 2), "extra": (1,)})
        self.assertIn("2 not saved (b, ...)", why)
        self.assertIn("1 saved and not in the model (extra)", why)
        self.assertIn("1 saved with another shape (w)", why)
        # No file at all (a library that saved another format).
        self.assertIn("3 not saved", cc.saved_differs(built, {}))


class PartDone(Dir):
    def test_a_folder_under_its_own_name_with_its_config(self):
        unet = cc.parts_of("sd15")[0]
        self.assertFalse(cc.part_done(self.dir, unet))
        os.makedirs(self.path("unet.tmp"))
        with open(self.path("unet.tmp", "config.json"), "w", encoding="utf-8") as f:
            f.write("{}")
        self.assertFalse(cc.part_done(self.dir, unet))   # being written
        os.replace(self.path("unet.tmp"), self.path("unet"))
        self.assertTrue(cc.part_done(self.dir, unet))


if __name__ == "__main__":
    unittest.main()
