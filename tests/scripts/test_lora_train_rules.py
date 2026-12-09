"""The rules of a LoRA training that need no model (scripts/lora_train_rules.py)."""
import os
import tempfile
import unittest

import graphs  # noqa: F401  (puts scripts/ on the path)
import lora_train_rules as rules
from lora_train_rules import TrainingInputError


class Pairs(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name, data=b""):
        with open(os.path.join(self.dir, name), "wb") as f:
            f.write(data)

    def test_images_with_their_captions_in_name_order(self):
        self.write("02_side.PNG")
        self.write("02_side.txt", b"kael_tw, 1boy,\r\n from side \r\n")
        self.write("01_front.jpg")
        # A byte order mark, as a Windows editor writes it, is no part of the first tag.
        self.write("01_front.txt", b"\xef\xbb\xbfkael_tw, 1boy")
        self.write("notes.md", b"not an image")
        self.write("01_front_te_outputs.npz")          # another trainer's cache
        pairs = rules.list_pairs(self.dir)
        self.assertEqual([os.path.basename(f) for f, _ in pairs], ["01_front.jpg", "02_side.PNG"])
        self.assertEqual([c for _, c in pairs], ["kael_tw, 1boy", "kael_tw, 1boy, from side"])

    def test_a_missing_caption_is_named(self):
        self.write("a.png")
        self.write("a.txt", b"tag")
        self.write("b.png")
        self.write("c.webp")
        with self.assertRaises(TrainingInputError) as raised:
            rules.list_pairs(self.dir)
        self.assertIn("b.png, c.webp", str(raised.exception))

    def test_nothing_to_train_on(self):
        with self.assertRaises(TrainingInputError):
            rules.list_pairs(self.dir)                              # no image
        with self.assertRaises(TrainingInputError):
            rules.list_pairs(os.path.join(self.dir, "missing"))     # no folder

    def test_an_image_list_keeps_only_its_images(self):
        self.write("a.png"); self.write("a.txt", b"one")
        self.write("b.png")                                  # no caption: not asked for, not looked at
        self.write("c.jpg"); self.write("c.txt", b"three")
        self.write("d.png"); self.write("d.txt", b"four")
        pairs = rules.list_pairs(self.dir, ["c.jpg", "a.png"])
        self.assertEqual([(os.path.basename(f), c) for f, c in pairs], [("a.png", "one"), ("c.jpg", "three")])
        # A listed image without a caption still stops the run, and is named.
        with self.assertRaises(TrainingInputError) as raised:
            rules.list_pairs(self.dir, ["a.png", "b.png"])
        self.assertIn("b.png", str(raised.exception))
        self.assertNotIn("a.png", str(raised.exception))

    def test_an_image_list_names_what_is_not_there(self):
        self.write("a.png"); self.write("a.txt", b"one")
        self.write("notes.txt", b"x")
        with self.assertRaises(TrainingInputError) as raised:
            rules.list_pairs(self.dir, ["a.png", "gone.png", "notes.txt"])
        self.assertIn("gone.png", str(raised.exception))
        self.assertIn("notes.txt", str(raised.exception))

    def test_reading_an_image_list(self):
        path = os.path.join(self.dir, "images.txt")
        with open(path, "wb") as f:
            f.write(b"\xef\xbb\xbfa.png\r\n\r\n  h\xc3\xa9ro 1.jpg  \r\n")
        self.assertEqual(rules.read_image_list(path), ["a.png", "h\u00e9ro 1.jpg"])
        with open(path, "wb") as f:
            f.write(b"\r\n \r\n")
        with self.assertRaises(TrainingInputError):
            rules.read_image_list(path)                      # names nothing
        with self.assertRaises(TrainingInputError):
            rules.read_image_list(os.path.join(self.dir, "missing.txt"))

    def test_an_empty_caption_is_a_caption(self):
        self.write("a.png")
        self.write("a.txt")
        self.assertEqual(rules.list_pairs(self.dir)[0][1], "")


class Trigger(unittest.TestCase):
    def test_put_first_when_absent(self):
        self.assertEqual(rules.with_trigger("1boy, solo", "kael_tw"), "kael_tw, 1boy, solo")
        self.assertEqual(rules.with_trigger("", " kael_tw "), "kael_tw")

    def test_left_alone_when_a_tag_is_it(self):
        self.assertEqual(rules.with_trigger("1boy, kael_tw , solo", "kael_tw"), "1boy, kael_tw , solo")
        # Part of another tag is not the trigger word.
        self.assertEqual(rules.with_trigger("kael_tw_young, solo", "kael_tw"), "kael_tw, kael_tw_young, solo")

    def test_no_trigger_word(self):
        self.assertEqual(rules.with_trigger("a style, a house", ""), "a style, a house")


class TrainSize(unittest.TestCase):
    def test_a_size_the_app_makes_is_kept(self):
        for size in ((1024, 1024), (832, 1216), (1216, 832), (768, 1344), (512, 512)):
            self.assertEqual(rules.train_size(*size), (size, size))

    def test_never_enlarged_and_cut_to_the_step(self):
        self.assertEqual(rules.train_size(600, 700), ((600, 700), (576, 640)))
        self.assertEqual(rules.crop_origin((600, 700), (576, 640)), (12, 30))

    def test_brought_under_the_area(self):
        self.assertEqual(rules.train_size(2048, 2048), ((1024, 1024), (1024, 1024)))
        resized, trained = rules.train_size(1000, 1500)
        self.assertEqual(trained, (832, 1216))
        self.assertLessEqual(resized[0] * resized[1], 1024 * 1024 * 1.01)
        self.assertAlmostEqual(resized[0] / resized[1], 1000 / 1500, places=2)

    def test_too_small(self):
        with self.assertRaises(TrainingInputError):
            rules.train_size(200, 900)
        with self.assertRaises(TrainingInputError):
            rules.train_size(0, 10)


def sdxl_linear_layers():
    """The diffusers paths of every linear layer in the transformer blocks of the
    SDXL UNet, from its layout: (block, attentions in it, transformer blocks in each)."""
    layout = [("down_blocks.1", 2, 2), ("down_blocks.2", 2, 10), ("mid_block", 1, 10),
              ("up_blocks.0", 3, 10), ("up_blocks.1", 3, 2)]
    inner = ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
             "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
             "ff.net.0.proj", "ff.net.2"]
    paths = []
    for block, attentions, depth in layout:
        for a in range(attentions):
            base = f"{block}.attentions.{a}"
            paths += [f"{base}.proj_in", f"{base}.proj_out"]
            paths += [f"{base}.transformer_blocks.{t}.{name}" for t in range(depth) for name in inner]
    return paths


class LayerNames(unittest.TestCase):
    def test_single_names(self):
        self.assertEqual(rules.ldm_layer_name("down_blocks.1.attentions.0.proj_in"),
                         "lora_unet_input_blocks_4_1_proj_in")
        self.assertEqual(
            rules.ldm_layer_name("mid_block.attentions.0.transformer_blocks.9.attn2.to_out.0"),
            "lora_unet_middle_block_1_transformer_blocks_9_attn2_to_out_0")
        self.assertEqual(
            rules.ldm_layer_name("up_blocks.1.attentions.2.transformer_blocks.1.ff.net.0.proj"),
            "lora_unet_output_blocks_5_1_transformer_blocks_1_ff_net_0_proj")
        with self.assertRaises(TrainingInputError):
            rules.ldm_layer_name("down_blocks.1.resnets.0.conv1")

    def test_the_names_of_a_file_sd_scripts_wrote(self):
        with open(os.path.join(os.path.dirname(__file__), "data", "sdxl_lora_layer_names.txt")) as f:
            expected = {line.strip() for line in f if line.strip() and not line.startswith("#")}
        ours = [rules.ldm_layer_name(p) for p in sdxl_linear_layers()]
        self.assertEqual(len(ours), 722)
        self.assertEqual(len(set(ours)), 722)
        self.assertEqual(set(ours), expected)


class Run(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(rules.total_steps(23, 10, 10), 2300)
        self.assertEqual(rules.total_steps(23, 10, 10, max_steps=10), 10)
        self.assertEqual(rules.total_steps(2, 1, 1, max_steps=10), 2)

    def test_where_the_files_are_written(self):
        # by repeats and epochs: the end of each epoch
        self.assertEqual(rules.epoch_ends(23, 10, 10), [230 * k for k in range(1, 11)])
        self.assertEqual(rules.epoch_ends(23, 10, 10, max_steps=10), [10])
        self.assertEqual(rules.epoch_ends(23, 10, 10, max_steps=500), [230, 460, 500])
        self.assertEqual(rules.epoch_ends(23, 10, 10, max_steps=460), [230, 460])
        self.assertEqual(rules.epoch_ends(2, 1, 1, max_steps=10), [2])
        # by a number of steps: ten files evenly spaced, the last at the last step
        self.assertEqual(rules.spaced_ends(2300), [230 * k for k in range(1, 11)])
        self.assertEqual(rules.spaced_ends(2305)[-1], 2305)
        self.assertEqual(rules.spaced_ends(25), [2, 5, 7, 10, 12, 15, 17, 20, 22, 25])
        self.assertEqual(rules.spaced_ends(10), list(range(1, 11)))
        self.assertEqual(rules.spaced_ends(3), [1, 2, 3])
        self.assertEqual(rules.spaced_ends(1), [1])
        for steps in (1, 7, 11, 99, 2300, 10001):
            ends = rules.spaced_ends(steps)
            self.assertEqual(ends, sorted(set(ends)))
            self.assertEqual(len(ends), min(10, steps))

    def test_times_seen(self):
        self.assertEqual(rules.times_seen(2300, 23), 100)
        self.assertEqual(rules.times_seen(2300, 22), 105)
        self.assertEqual(rules.times_seen(10, 22), 1)    # never "0 times"
        self.assertEqual(rules.times_seen(1, 500), 1)
        self.assertEqual(rules.times_seen(10, 0), 0)

    def test_epoch_files(self):
        out = os.path.join("loras", "kael_tw_v2.safetensors")
        self.assertEqual(rules.epoch_file(out, 3, last=False),
                         os.path.join("loras", "kael_tw_v2-000003.safetensors"))
        self.assertEqual(rules.epoch_file(out, 10, last=True), out)

    def test_header_holds_strings_and_the_trigger_word(self):
        meta = rules.header_metadata(trigger=" kael_tw ", rank=16, alpha=8, checkpoint="/m/anim.safetensors",
                                     learning_rate=1e-4, images=23, repeats=10, epoch=8, steps=1840, seed=1)
        self.assertTrue(all(isinstance(v, str) for v in meta.values()))
        self.assertEqual(meta["imagegen.trigger_word"], "kael_tw")
        self.assertEqual((meta["ss_network_dim"], meta["ss_network_alpha"]), ("16", "8.0"))
        self.assertEqual((meta["ss_sd_model_name"], meta["ss_num_train_images"], meta["ss_steps"]),
                         ("anim.safetensors", "230", "1840"))


if __name__ == "__main__":
    unittest.main()
