"""What the SD 1.5 and the SDXL exports ask for, component by component
(scripts/export_onnx_models.py, sdxl_export_onnx_models.py).

The pipeline is a stand-in and nothing is traced: export_component_to_dir only
records the description it is given (the names, the free axes, the float type
of the weights and of the trace inputs at that moment, the graph fixes, what is
released after), and model.json is the real writer's. The tables below are what
the imports of December 2026 ask for; a change of the scripts that moves one of
them changes every model imported after it.

Skipped where torch or diffusers is not installed."""
import contextlib
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import graphs  # noqa: F401  (puts scripts/ on the path)

try:
    import torch
    import export_common
    import export_onnx_models as sd15
    import sdxl_export_onnx_models as sdxl
except ImportError:
    torch = None

SCRIPTS = os.path.dirname(os.path.abspath(graphs.__file__ if torch is None else export_common.__file__))

BATCH = {0: "batch"}
SPATIAL = {0: "batch", 2: "height", 3: "width"}
FLAGS = ("do_constant_folding", "fix_fp32_constants", "fix_attention_sqrt_cast", "fix_resize_fp16",
         "convert_to_fp16", "simplify", "export_lora_weights", "skip_if_complete", "validate")


def stand_in_pipeline(dtype, *, second_encoder, scaling_factor):
    """A pipeline whose parts hold one weight each, so that the float type a part has
    when its description is made can be read."""
    class Part(torch.nn.Module):
        def __init__(self, **config):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(**config)

    class TextEncoder(Part):
        def __init__(self):
            super().__init__()
            self.text_model = torch.nn.Identity()   # the nested name the exports keep

    pipe = SimpleNamespace(
        text_encoder=TextEncoder().to(dtype),
        tokenizer=SimpleNamespace(vocab_size=1000),
        unet=Part(cross_attention_dim=2048).to(dtype),
        vae=Part(scaling_factor=scaling_factor).to(dtype),
        slicing=False,
    )
    pipe.enable_attention_slicing = lambda: setattr(pipe, "slicing", True)
    if second_encoder:
        pipe.text_encoder_2 = TextEncoder().to(dtype)
        pipe.tokenizer_2 = SimpleNamespace(vocab_size=1000)
    return pipe


class Recorded:
    """One export, run on the stand-in: what was asked of each step."""

    def __init__(self, export, *, second_encoder, scaling_factor, env=None, **options):
        self.specs = []
        self.dependencies = None
        self.family = None
        self.loaded = None
        names = {}

        def load(pipeline_class, model_file, **kwargs):
            self.loaded = (pipeline_class.__name__, model_file, kwargs)
            self.pipe = stand_in_pipeline(kwargs["torch_dtype"], second_encoder=second_encoder,
                                          scaling_factor=scaling_factor)
            names.update({id(v): k for k, v in vars(self.pipe).items()})
            names[id(self.pipe)] = "pipe"
            return self.pipe

        def record(output_dir, spec):
            self.specs.append({
                "step": spec.step_name,
                "component": spec.component_name,
                "file": spec.filename,
                "wrapper": type(spec.model).__name__,
                "eval": not spec.model.training,
                "weights": str(next(spec.model.parameters()).dtype).replace("torch.", ""),
                "trace": [(str(t.dtype).replace("torch.", ""), tuple(t.shape)) for t in spec.dummy_inputs],
                "inputs": spec.input_names,
                "outputs": spec.output_names,
                "axes": spec.dynamic_axes,
                "exporter": spec.exporter,
                "flags": {f for f in FLAGS if getattr(spec, f)},
                "releases": [names[id(o)] for o in spec.release_after],
            })
            return export_common.exported_component(spec)

        stand_ins = {
            "load_single_file_pipeline": load,
            "export_component_to_dir": record,
            "check_model_file": lambda path: None,
            "check_dependencies": lambda required: setattr(self, "dependencies", list(required)),
            "prepare_libraries_for_export": lambda family: setattr(self, "family", family),
        }
        with contextlib.ExitStack() as stack:
            # In every module of scripts/ that has the name: where a function
            # lives may change, what the export asks for may not.
            for module in list(sys.modules.values()):
                file = getattr(module, "__file__", None)
                if not file or os.path.dirname(os.path.abspath(file)) != SCRIPTS:
                    continue
                for name, stand_in in stand_ins.items():
                    if hasattr(module, name):
                        stack.enter_context(mock.patch.object(module, name, stand_in))
            environment = {k: v for k, v in os.environ.items() if k != "IMAGEGEN_DEBUG_SD15_UNET_FP32"}
            environment.update(env or {})
            stack.enter_context(mock.patch.dict(os.environ, environment, clear=True))
            out = stack.enter_context(tempfile.TemporaryDirectory())
            export("model.safetensors", out, **options)
            with open(os.path.join(out, "model.json"), encoding="utf-8") as f:
                self.model_json = json.load(f)

    def step(self, component):
        (found,) = [s for s in self.specs if s["component"] == component]
        return found


def spec(step, component, wrapper, weights, trace, inputs, outputs, axes, exporter, flags, releases=()):
    return {"step": step, "component": component, "file": component + ".onnx", "wrapper": wrapper,
            "eval": True, "weights": weights, "trace": trace, "inputs": inputs, "outputs": outputs,
            "axes": axes, "exporter": exporter, "flags": set(flags), "releases": list(releases)}


def with_weights(component):
    return {"onnx": component + ".onnx", "weights": component + "_weights.safetensors"}


def without_weights(component):
    return {"onnx": component + ".onnx"}


IDS = [("int64", (1, 77))]


@unittest.skipIf(torch is None, "torch or diffusers is not installed")
class Sd15(unittest.TestCase):
    maxDiff = None

    def run_export(self, **options):
        return Recorded(sd15.export_sd15, second_encoder=False, scaling_factor=0.18215, **options)

    EXPECTED = None

    @classmethod
    def setUpClass(cls):
        cls.EXPECTED = [
            # fp32 whatever the pipeline's type: an fp16 text encoder collapses on the card.
            spec("1/4  Text encoder", "text_encoder", "CLIPTextEncoderClipSkip2", "float32", IDS,
                 ["input_ids"], ["text_embeds", "hidden_latent"],
                 {"input_ids": BATCH, "text_embeds": BATCH, "hidden_latent": BATCH},
                 "legacy", {"export_lora_weights"}, ["text_encoder", "tokenizer"]),
            # Traced in fp32, converted to fp16 after: no Resize fix, the converter keeps it fp32.
            spec("2/4  UNet", "unet", "UNetWrapper", "float32",
                 [("float32", (1, 4, 64, 64)), ("float32", (1,)), ("float32", (1, 77, 768))],
                 ["latent", "timestep", "encoder_hidden_states"], ["latent_out"],
                 {"latent": SPATIAL, "timestep": BATCH, "encoder_hidden_states": BATCH, "latent_out": SPATIAL},
                 "legacy", {"convert_to_fp16", "export_lora_weights"}, ["unet"]),
            # fp32: the fp16 decoder gives NaN on large latents.
            spec("3/4  VAE decoder", "vae_decoder", "VAEDecoderWrapper", "float32", [("float32", (1, 4, 8, 8))],
                 ["latent"], ["image"], {"latent": SPATIAL, "image": SPATIAL}, "legacy", set()),
            spec("4/4  VAE encoder", "vae_encoder", "VAEEncoderWrapper", "float16", [("float16", (1, 3, 64, 64))],
                 ["image"], ["moments"], {"image": SPATIAL, "moments": SPATIAL},
                 "legacy", {"fix_resize_fp16"}, ["vae", "pipe"]),
        ]

    def test_the_four_components(self):
        run = self.run_export()
        self.assertEqual(run.specs, self.EXPECTED)

    def test_the_load_and_its_checks(self):
        run = self.run_export()
        self.assertEqual(run.loaded, ("StableDiffusionPipeline", "model.safetensors", {"torch_dtype": torch.float16}))
        self.assertEqual(run.family, "sd15")
        self.assertEqual(run.dependencies,
                         ["torch", "diffusers", "transformers", "onnx", "onnxscript", "onnxconverter_common"])

    def test_model_json(self):
        self.assertEqual(self.run_export().model_json, {
            "type": "sd15",
            "vae_scaling_factor": 0.18215,
            "components": {"text_encoder": with_weights("text_encoder"), "unet": with_weights("unet"),
                           "vae_decoder": without_weights("vae_decoder"),
                           "vae_encoder": without_weights("vae_encoder")},
        })

    def test_resume_and_validate_reach_every_component(self):
        run = self.run_export(resume=True, validate=True)
        for got, expected in zip(run.specs, self.EXPECTED, strict=True):
            self.assertEqual(got["flags"], expected["flags"] | {"skip_if_complete", "validate"}, got["component"])

    def test_the_debug_variable_keeps_the_unet_fp32(self):
        run = self.run_export(env={"IMAGEGEN_DEBUG_SD15_UNET_FP32": "1"})
        self.assertEqual(run.step("unet")["flags"], {"export_lora_weights"})
        self.assertEqual([s["flags"] for s in run.specs if s["component"] != "unet"],
                         [s["flags"] for s in self.EXPECTED if s["component"] != "unet"])


@unittest.skipIf(torch is None, "torch or diffusers is not installed")
class Sdxl(unittest.TestCase):
    maxDiff = None

    def run_export(self, **options):
        return Recorded(sdxl.export_sdxl, second_encoder=True, scaling_factor=0.13025, **options)

    @staticmethod
    def text_encoders():
        return [
            spec("1/5  Text encoder (CLIP-L)", "text_encoder", "CLIPL_Wrapper", "float32", IDS,
                 ["input_ids"], ["hidden_states"], {"input_ids": BATCH, "hidden_states": BATCH},
                 "legacy", {"export_lora_weights"}, ["text_encoder", "tokenizer"]),
            spec("2/5  Text encoder 2 (OpenCLIP-G)", "text_encoder_2", "OpenCLIPG_Wrapper", "float32", IDS,
                 ["input_ids"], ["hidden_states", "text_embeds"],
                 {"input_ids": BATCH, "hidden_states": BATCH, "text_embeds": BATCH},
                 "legacy", {"export_lora_weights"}, ["text_encoder_2", "tokenizer_2"]),
        ]

    @staticmethod
    def unet(latent_side, latent_axes):
        return spec("3/5  UNet", "unet", "UNetWrapper", "float16",
                    [("float16", (1, 4, latent_side, latent_side)), ("float16", (1,)), ("float16", (1, 77, 2048)),
                     ("float16", (1, 1280)), ("float16", (1, 6))],
                    ["latent", "timestep", "encoder_hidden_states", "text_embeds", "time_ids"], ["latent_out"],
                    {"latent": latent_axes, "timestep": BATCH, "encoder_hidden_states": BATCH,
                     "text_embeds": BATCH, "time_ids": BATCH, "latent_out": latent_axes},
                    "legacy",
                    {"fix_fp32_constants", "fix_attention_sqrt_cast", "fix_resize_fp16", "export_lora_weights"},
                    ["unet"])

    # What the app's import asks for: free height and width, traced small, no spare decoder.
    def dynamic(self):
        return self.text_encoders() + [
            self.unet(16, SPATIAL),
            spec("4/5  VAE decoder", "vae_decoder", "VAEDecoderWrapper", "float16", [("float16", (1, 4, 8, 8))],
                 ["latent"], ["image"], {"latent": SPATIAL, "image": SPATIAL}, "legacy", {"fix_resize_fp16"}),
            spec("5/5  VAE encoder", "vae_encoder", "VAEEncoderWrapper", "float16", [("float16", (1, 3, 64, 64))],
                 ["image"], ["moments"], {"image": SPATIAL, "moments": SPATIAL},
                 "legacy", {"fix_resize_fp16"}, ["vae", "pipe"]),
        ]

    # --static: the size fixed at 1024, the VAE through dynamo with the fp32-constant fix.
    def static(self):
        return self.text_encoders() + [
            self.unet(128, BATCH),
            spec("4/5  VAE decoder", "vae_decoder", "VAEDecoderWrapper", "float16", [("float16", (1, 4, 128, 128))],
                 ["latent"], ["image"], None, "dynamo", {"fix_fp32_constants", "fix_resize_fp16"}),
            spec("5/5  VAE encoder", "vae_encoder", "VAEEncoderWrapper", "float16", [("float16", (1, 3, 1024, 1024))],
                 ["image"], ["moments"], None, "dynamo", {"fix_fp32_constants", "fix_resize_fp16"},
                 ["vae", "pipe"]),
        ]

    COMPONENTS = {"text_encoder": with_weights("text_encoder"), "text_encoder_2": with_weights("text_encoder_2"),
                  "unet": with_weights("unet"), "vae_decoder": without_weights("vae_decoder"),
                  "vae_encoder": without_weights("vae_encoder")}

    def test_the_apps_import(self):
        run = self.run_export(dynamic_spatial=True, emit_fp32_hedge=False)
        self.assertEqual(run.specs, self.dynamic())
        self.assertEqual(run.model_json, {"type": "sdxl", "vae_scaling_factor": 0.13025,
                                          "components": self.COMPONENTS})

    def test_the_load_and_its_checks(self):
        run = self.run_export(dynamic_spatial=True)
        self.assertEqual(run.loaded,
                         ("StableDiffusionXLPipeline", "model.safetensors", {"torch_dtype": torch.float32}))
        self.assertEqual(run.family, "sdxl")
        self.assertEqual(run.dependencies, ["torch", "diffusers", "transformers", "onnx", "onnxscript"])
        self.assertFalse(run.pipe.slicing)

    def test_the_spare_fp32_decoder(self):
        # Made from the fp32 weights, before the VAE is cast for the decoder proper;
        # a spare file, absent from model.json.
        run = self.run_export(dynamic_spatial=True, emit_fp32_hedge=True)
        expected = self.dynamic()
        expected.insert(3, spec("4a/5  VAE decoder (fp32 hedge)", "vae_decoder_fp32", "VAEDecoderWrapper",
                                "float32", [("float32", (1, 4, 8, 8))], ["latent"], ["image"],
                                {"latent": SPATIAL, "image": SPATIAL}, "legacy", set()))
        self.assertEqual(run.specs, expected)
        self.assertEqual(run.model_json["components"], self.COMPONENTS)

    def test_static(self):
        run = self.run_export()
        self.assertEqual(run.specs, self.static())
        self.assertEqual(run.model_json["components"], self.COMPONENTS)
        # The spare decoder is of the dynamic export only.
        self.assertEqual(self.run_export(emit_fp32_hedge=True).specs, self.static())

    def test_resume_and_validate_reach_every_component(self):
        run = self.run_export(dynamic_spatial=True, emit_fp32_hedge=True, resume=True, validate=True)
        for got in run.specs:
            self.assertLessEqual({"skip_if_complete", "validate"}, got["flags"], got["component"])

    def test_simplify_vae_is_the_decoders(self):
        run = self.run_export(dynamic_spatial=True, simplify_vae=True)
        self.assertEqual([s["component"] for s in run.specs if "simplify" in s["flags"]], ["vae_decoder"])
        self.assertEqual(run.dependencies, ["torch", "diffusers", "transformers", "onnx", "onnxscript", "onnxsim"])

    def test_optimize_memory_slices_the_attention(self):
        self.assertTrue(self.run_export(dynamic_spatial=True, optimize_memory=True).pipe.slicing)


if __name__ == "__main__":
    unittest.main()
