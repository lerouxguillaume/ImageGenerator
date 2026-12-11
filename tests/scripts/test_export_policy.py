"""What each family's export asks for (scripts/export_policy.py). No torch."""
import unittest

import graphs  # noqa: F401  (puts scripts/ on the path)
import export_policy as ep

COMPONENTS = ["unet", "vae_decoder", "vae_encoder", "text_encoder", "text_encoder_2"]
SPATIAL = {0: "batch", 2: "height", 3: "width"}


def spatial_names(axes):
    return sorted(name for name, a in (axes or {}).items() if 2 in a or 3 in a)


class SD15(unittest.TestCase):
    def setUp(self):
        self.p = ep.SD15ExportPolicy()

    def test_every_component_is_traced_by_the_legacy_exporter(self):
        self.assertEqual(self.p.model_type, "sd15")
        self.assertEqual((self.p.unet_exporter(), self.p.vae_exporter(), self.p.vae_encoder_exporter()),
                         ("legacy", "legacy", "legacy"))

    def test_height_and_width_are_free_everywhere(self):
        self.assertEqual(spatial_names(self.p.unet_dynamic_axes()), ["latent", "latent_out"])
        self.assertEqual(self.p.vae_dynamic_axes(), {"latent": SPATIAL, "image": SPATIAL})
        self.assertEqual(self.p.vae_encoder_dynamic_axes(), {"image": SPATIAL, "moments": SPATIAL})

    def test_only_the_resize_fix(self):
        for name in COMPONENTS:
            self.assertFalse(self.p.should_fix_fp32_constants(name), name)
            self.assertFalse(self.p.should_fix_attention_sqrt_cast(name), name)
        # Of the encoder only: the UNet is converted from fp32, the decoder is fp32.
        self.assertEqual([n for n in COMPONENTS if self.p.should_fix_resize_fp16(n)], ["vae_encoder"])


class SDXL(unittest.TestCase):
    def test_static_is_the_default_and_uses_dynamo_for_the_vae(self):
        p = ep.SDXLExportPolicy()
        self.assertEqual(p.model_type, "sdxl")
        self.assertFalse(p.dynamic_spatial)
        self.assertEqual((p.unet_exporter(), p.vae_exporter(), p.vae_encoder_exporter()),
                         ("legacy", "dynamo", "dynamo"))
        self.assertEqual(spatial_names(p.unet_dynamic_axes()), [])
        self.assertIsNone(p.vae_dynamic_axes())
        self.assertIsNone(p.vae_encoder_dynamic_axes())

    def test_dynamic_frees_height_and_width_and_leaves_dynamo(self):
        # Dynamo cannot say a free height or width: a policy that asked for both
        # would be refused by onnx_export (test_export_routing).
        p = ep.SDXLExportPolicy(dynamic_spatial=True)
        self.assertEqual((p.unet_exporter(), p.vae_exporter(), p.vae_encoder_exporter()),
                         ("legacy", "legacy", "legacy"))
        self.assertEqual(spatial_names(p.unet_dynamic_axes()), ["latent", "latent_out"])
        self.assertEqual(p.vae_dynamic_axes(), {"latent": SPATIAL, "image": SPATIAL})
        self.assertEqual(p.vae_encoder_dynamic_axes(), {"image": SPATIAL, "moments": SPATIAL})

    def test_the_unet_inputs_of_sdxl(self):
        for dynamic in (False, True):
            axes = ep.SDXLExportPolicy(dynamic_spatial=dynamic).unet_dynamic_axes()
            self.assertEqual(axes["text_embeds"], {0: "batch"})
            self.assertEqual(axes["time_ids"], {0: "batch"})

    def test_the_fp32_constants_fix_skips_the_dynamic_vae(self):
        # On the dynamic VAE graphs the fix leaves a Div with one fp16 and one
        # fp32 operand, and ONNX Runtime refuses the file at load.
        static, dynamic = ep.SDXLExportPolicy(), ep.SDXLExportPolicy(dynamic_spatial=True)
        self.assertEqual([n for n in COMPONENTS if static.should_fix_fp32_constants(n)],
                         ["unet", "vae_decoder", "vae_encoder"])
        self.assertEqual([n for n in COMPONENTS if dynamic.should_fix_fp32_constants(n)], ["unet"])

    def test_the_other_fixes(self):
        for p in (ep.SDXLExportPolicy(), ep.SDXLExportPolicy(dynamic_spatial=True)):
            self.assertEqual([n for n in COMPONENTS if p.should_fix_attention_sqrt_cast(n)], ["unet"])
            self.assertTrue(all(p.should_fix_resize_fp16(n) for n in COMPONENTS))


class Base(unittest.TestCase):
    def test_a_family_must_say_its_axes(self):
        p = ep.ExportPolicy()
        self.assertRaises(NotImplementedError, p.unet_dynamic_axes)
        self.assertRaises(NotImplementedError, p.vae_dynamic_axes)

    def test_the_encoder_follows_the_decoder_unless_said(self):
        class Dynamo(ep.ExportPolicy):
            def vae_exporter(self):
                return "dynamo"
        self.assertEqual(Dynamo().vae_encoder_exporter(), "dynamo")
        self.assertIsNone(Dynamo().vae_encoder_dynamic_axes())


if __name__ == "__main__":
    unittest.main()
