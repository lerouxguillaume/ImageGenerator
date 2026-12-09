"""scripts/train_lora.py on a stand-in UNet a few numbers wide: where the LoRA
layers go, that they start as nothing, and the file they are written to.
Needs torch (on the processor); skipped in a Python without it."""
import json
import os
import struct
import tempfile
import unittest

import graphs  # noqa: F401  (puts scripts/ on the path)

try:
    import torch
except ImportError:  # the script tests ask for onnx and numpy only
    torch = None


def stand_in_unet():
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = torch.nn.Linear(8, 8, bias=False)
            self.to_out = torch.nn.ModuleList([torch.nn.Linear(8, 8), torch.nn.Dropout(0.0)])

        def forward(self, x):
            return self.to_out[0](self.to_q(x))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = torch.nn.LayerNorm(8)
            self.attn1 = Attention()

        def forward(self, x):
            return self.attn1(self.norm1(x))

    class Transformer2DModel(torch.nn.Module):          # the class name is the rule
        def __init__(self):
            super().__init__()
            self.proj_in = torch.nn.Linear(8, 8)
            self.transformer_blocks = torch.nn.ModuleList([Block()])
            self.proj_out = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.proj_out(self.transformer_blocks[0](self.proj_in(x)))

    class Resnet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.time_emb_proj = torch.nn.Linear(8, 8)   # linear, but in no transformer block

        def forward(self, x):
            return self.time_emb_proj(x)

    class Down(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.resnets = torch.nn.ModuleList([Resnet()])
            self.attentions = torch.nn.ModuleList([Transformer2DModel()])

        def forward(self, x):
            return self.attentions[0](self.resnets[0](x))

    class UNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down_blocks = torch.nn.ModuleList([torch.nn.Identity(), Down()])

        def forward(self, x):
            return self.down_blocks[1](x)

    return UNet()


@unittest.skipIf(torch is None, "torch is not installed")
class LoraLayers(unittest.TestCase):
    def setUp(self):
        import train_lora
        self.tl = train_lora
        torch.manual_seed(0)
        self.unet = stand_in_unet().requires_grad_(False)
        self.x = torch.randn(2, 8)
        self.before = self.unet(self.x)
        self.layers = self.tl.add_lora(self.unet, rank=4, alpha=2.0, device="cpu")

    def test_on_the_linear_layers_of_the_transformer_blocks_only(self):
        base = "lora_unet_input_blocks_4_1_"
        self.assertEqual(sorted(self.layers), sorted(
            base + n for n in ("proj_in", "proj_out", "transformer_blocks_0_attn1_to_q",
                               "transformer_blocks_0_attn1_to_out_0")))
        self.assertIsInstance(self.unet.down_blocks[1].resnets[0].time_emb_proj, torch.nn.Linear)
        trained = [n for n, p in self.unet.named_parameters() if p.requires_grad]
        self.assertEqual(len(trained), 8)
        self.assertTrue(all(".down." in n or ".up." in n for n in trained))

    def test_starts_as_nothing_and_learns(self):
        self.assertTrue(torch.equal(self.unet(self.x), self.before))
        params = [p for p in self.unet.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-2)
        for _ in range(3):
            loss = (self.unet(self.x) - 1.0).pow(2).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        self.assertFalse(torch.equal(self.unet(self.x), self.before))

    def test_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "t.safetensors")
            self.tl.save_lora(self.layers, path, 2.0, {"imagegen.trigger_word": "kael_tw"})
            self.assertEqual(os.listdir(os.path.dirname(path)), ["t.safetensors"])   # no .partial left
            with open(path, "rb") as f:
                header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        self.assertEqual(header.pop("__metadata__"), {"imagegen.trigger_word": "kael_tw"})
        name = "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q"
        self.assertEqual(len(header), 12)
        self.assertEqual(header[name + ".lora_down.weight"]["shape"], [4, 8])
        self.assertEqual(header[name + ".lora_up.weight"]["shape"], [8, 4])
        self.assertEqual(header[name + ".alpha"]["shape"], [])
        self.assertEqual({t["dtype"] for t in header.values()}, {"F16"})


if __name__ == "__main__":
    unittest.main()
