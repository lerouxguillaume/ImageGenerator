"""The messages as the engine reads and writes them (engine/messages.py)."""
import json

import pytest
import toy

from engine import PROTOCOL_VERSION, messages


def parse(message) -> messages.Request:
    return messages.parse_request(json.dumps(message))


def a_job(**changes) -> dict:
    job = {"type": "job", "id": 3, "model_dir": "m", "width": 512, "height": 768, "steps": 20,
           "sampler": "dpmpp_2m", "schedule": "karras", "guidance": 7, "negative_guidance": 7.0,
           "cfg_rescale": 0.0, "crop_top": 0, "crop_left": 0, "prompt": [toy.chunk((1, 2))],
           "negative": [toy.chunk()], "loras": [], "images": [{"seed": 42, "noise": "n", "output": "o"}],
           "start_step": 0, "preview": False}
    job.update(changes)
    return job


def test_the_small_requests():
    assert parse({"type": "load", "id": 1, "model_dir": "/m"}) == messages.Load(1, "/m")
    assert parse({"type": "release", "id": 2}) == messages.Release(2)
    assert parse({"type": "cancel", "id": 7}) == messages.Cancel(7)


def test_a_job():
    job = parse(a_job())
    assert isinstance(job, messages.Job)
    assert (job.id, job.width, job.height, job.steps) == (3, 512, 768, 20)
    assert job.guidance == 7.0 and isinstance(job.guidance, float)
    assert job.prompt[0].ids[:4] == (toy.BEGIN, 1, 2, toy.END)
    assert job.prompt[0].ids_2 is None
    assert job.images == (messages.ImageSpec(42, "n", "o"),)


def test_the_loras_of_a_job():
    assert parse(a_job()).loras == ()
    job = parse(a_job(loras=[{"path": "/l/a.safetensors", "strength": 0.8}, {"path": "b", "strength": -1}]))
    assert job.loras == (messages.Lora("/l/a.safetensors", 0.8), messages.Lora("b", -1.0))
    without = a_job()
    del without["loras"]
    refused(without, "no \"loras\"")
    refused(a_job(loras=[{"path": "a"}]), "no \"strength\"")
    refused(a_job(loras=[{"path": "", "strength": 1}]), "\"path\" is not a text")
    refused(a_job(loras=[{"path": "a", "strength": "1"}]), "\"strength\" is not a number")
    refused(a_job(loras=["a.safetensors"]), "a LoRA of the job: not an object")


def test_the_source_of_an_edit():
    plain = parse(a_job())
    assert plain.source is None and plain.start_step == 0
    edit = parse(a_job(source="/run/source.rgb", start_step=12))
    assert (edit.source, edit.start_step) == ("/run/source.rgb", 12)
    without = a_job()
    del without["start_step"]
    refused(without, "no \"start_step\"")
    refused(a_job(source="s", start_step=20), "leaves no step of 20 to run")
    refused(a_job(start_step=5), "with no \"source\" to start from")
    # Nothing of the image would be read: not taken in silence.
    refused(a_job(source="s"), "reads nothing of it")
    refused(a_job(source="", start_step=5), "\"source\" is not a text")
    refused(a_job(source="s", start_step=1.5), "\"start_step\" is not a whole number")


def test_the_hires_pass_of_a_job():
    def with_hires(**changes) -> dict:
        second = toy.hires("pixel", 768, 1152, base=(512, 768)) | changes
        return a_job(hires=second, images=[{"seed": 42, "noise": "n", "output": "o", "hires_noise": "h"}])

    assert parse(a_job()).hires is None and parse(a_job()).images[0].hires_noise is None
    job = parse(with_hires())
    assert job.hires == messages.Hires("pixel", 768, 1152, 768, 1152, 0, 0, 4, 2)
    assert job.images[0].hires_noise == "h"
    # A pass of another shape than the first: the enlargement covers it, in
    # the units of what is enlarged.
    wide = toy.hires("latent", 896, 640, base=(768, 512))
    assert (wide["resize_width"], wide["resize_height"], wide["left"], wide["top"]) == (120, 80, 4, 0)
    refused(with_hires(mode="esrgan"), "does not know the hires mode \"esrgan\"")
    # With an upscaler: its plan over the first pass's image, and its result
    # (4 times here) reduced to the pass.
    def with_upscaler(**changes) -> dict:
        second = toy.hires("upscaler", 768, 1152, base=(512, 768), upscaler="/u/x4.safetensors", scale=4,
                           tile=256, overlap=16) | changes
        return a_job(hires=second, images=[{"seed": 42, "noise": "n", "output": "o", "hires_noise": "h"}])

    upscaled = parse(with_upscaler()).hires
    assert upscaled.mode == "upscaler" and (upscaled.resize_width, upscaled.resize_height) == (768, 1152)
    assert upscaled.upscaler == messages.TilePlan("/u/x4.safetensors", 4, 256, 256, (0, 240, 256), (0, 240, 480, 512),
                                                  tuple((i + 1) / 65 for i in range(64)), False)
    assert job.hires.upscaler is None
    without = with_upscaler()
    del without["hires"]["upscaler"]
    refused(without, "no \"upscaler\"")
    refused(with_hires(upscaler=toy.tile_plan("u", 512, 768, 4, 256, 16)), "does not know \"upscaler\"")
    broken = with_upscaler()
    broken["hires"]["upscaler"]["xs"] = [0, 300]
    refused(broken, "do not cover the image's 512 pixels")
    broken = with_upscaler()
    broken["hires"]["upscaler"]["denoise"] = 1
    refused(broken, "does not know \"denoise\"")
    refused(with_hires(width=770), "not a size in eighths")
    refused(with_hires(start_step=4), "leaves no step of 4 to run")
    refused(with_hires(left=1), "outside its enlargement")
    refused(with_hires(resize_width=400, width=400), "smaller than the first pass's")
    refused(with_hires(tile=64), "does not know \"tile\"")
    without = with_hires()
    del without["hires"]["steps"]
    refused(without, "no \"steps\"")
    # The noise of the pass and the pass come together.
    refused(a_job(hires=toy.hires("pixel", 768, 1152, base=(512, 768))), "no \"hires_noise\"")
    refused(a_job(images=[{"seed": 1, "noise": "n", "output": "o", "hires_noise": "h"}]), "no hires pass")


def an_upscale(**changes) -> dict:
    message = {"type": "upscale", "id": 3, "model": "/u/x.safetensors", "input": "i", "width": 40, "height": 24,
               "output": "o", "scale": 2, "tile_width": 16, "tile_height": 16, "xs": [0, 12, 24], "ys": [0, 8],
               "ramp": [0.2, 0.4, 0.6, 0.8], "on_cpu": False}
    message.update(changes)
    return message


def test_an_upscale():
    request = parse(an_upscale())
    assert isinstance(request, messages.Upscale)
    plan = request.plan
    assert (plan.model, request.width, request.height, plan.scale) == ("/u/x.safetensors", 40, 24, 2)
    assert plan.xs == (0, 12, 24) and plan.ys == (0, 8) and plan.ramp == (0.2, 0.4, 0.6, 0.8)
    assert plan.on_cpu is False and parse(an_upscale(on_cpu=True)).plan.on_cpu is True
    # An image smaller than a tile is one tile of its own size, with no ramp to meet.
    small = parse(an_upscale(width=10, height=6, tile_width=10, tile_height=6, xs=[0], ys=[0])).plan
    assert (small.tile_width, small.tile_height) == (10, 6)
    # The tiles cover the image, each inside it: a pixel no tile reads would have no weight.
    for xs in ([0, 12], [0, 20, 24], [4, 12, 24], [0, 12, 30], []):
        refused(an_upscale(xs=xs), "\"xs\"")
    refused(an_upscale(ys=[0, 8.5]), "not a whole number")
    refused(an_upscale(ramp=[0.0, 0.5]), "not above 0 and at most 1")
    refused(an_upscale(ramp=[0.1] * 17), "more than half a tile")
    refused(an_upscale(on_cpu="no"), "\"on_cpu\" is not true or false")
    refused(an_upscale(tile_width=64), "\"tile_width\" is 64, outside 1 to 40")
    refused(an_upscale(denoise=0.5), "does not know \"denoise\"")
    without = an_upscale()
    del without["ramp"]
    refused(without, "no \"ramp\"")
    assert messages.tile(3, 2, 6) == {"type": "tile", "id": 3, "tile": 2, "tiles": 6}


def test_a_chunk_with_the_second_encoders_ids():
    job = parse(a_job(prompt=[toy.chunk((1,), second=True)], negative=[toy.chunk((), second=True)]))
    assert job.prompt[0].ids_2[:4] == (toy.BEGIN, 1, toy.END, 0)


def refused(message, part: str, id=3):
    with pytest.raises(messages.BadMessage) as caught:
        messages.parse_request(message if isinstance(message, str) else json.dumps(message))
    assert part in caught.value.message
    assert caught.value.id == id


def test_a_line_that_is_no_request():
    refused("{not json", "not JSON", id=None)
    refused("[1, 2]", "not an object", id=None)
    refused({"type": "load", "model_dir": "m"}, "no \"id\"", id=None)
    refused({"type": "load", "id": "1", "model_dir": "m"}, "whole number", id=None)
    refused({"id": 3}, "no \"type\"")
    refused({"type": "detail", "id": 3}, "does not know the request \"detail\"")


def test_a_field_the_engine_does_not_know_is_refused():
    # Ignored, it would be a part of the image asked for and not given.
    refused(a_job(control={"strength": 1}), "does not know \"control\"")
    refused(a_job(loras=[{"path": "x", "strength": 1.0, "block_weights": [1, 0]}]), "does not know \"block_weights\"")
    refused({"type": "release", "id": 3, "force": True}, "does not know \"force\"")
    refused(a_job(images=[{"seed": 1, "noise": "n", "output": "o", "mask": "m"}]), "does not know \"mask\"")


def test_a_field_missing_or_of_another_type():
    job = a_job()
    del job["steps"]
    refused(job, "no \"steps\"")
    refused(a_job(steps="20"), "\"steps\" is not a whole number")
    refused(a_job(steps=True), "\"steps\" is not a whole number")
    refused(a_job(steps=0), "outside 1 to")
    refused(a_job(guidance="high"), "\"guidance\" is not a number")
    refused(a_job(model_dir=""), "\"model_dir\" is not a text")
    refused(a_job(images=[]), "\"images\" has 0 items")


def test_a_size_that_is_not_in_eighths():
    refused(a_job(width=500), "not a size in eighths")


def test_the_prompts_chunks():
    short = toy.chunk()
    short["ids"] = short["ids"][:76]
    refused(a_job(prompt=[short]), "\"ids\" has 76 items")
    refused(a_job(prompt=[toy.chunk(), toy.chunk()]), "same number of chunks")
    bad = toy.chunk()
    bad["ids"][3] = 1.5
    refused(a_job(prompt=[bad]), "token id is not a whole number")
    bad = toy.chunk()
    bad["weights"][3] = "1"
    refused(a_job(prompt=[bad]), "weight is not a number")


def test_what_goes_out_is_one_ascii_line():
    message = messages.image(4, 1, "/tmp/été/a.rgb", 512, 512)
    line = messages.encode(message)
    assert "\n" not in line and line.isascii()
    assert json.loads(line) == message


def test_the_answers():
    assert messages.ready({"torch": "2"}, {"kind": "cpu"})["protocol"] == PROTOCOL_VERSION
    assert messages.done(1) == {"type": "done", "id": 1, "stopped": False}
    assert messages.done(1, stopped=True)["stopped"] is True
    assert messages.done(1, images=2, skipped=0)["images"] == 2
    assert messages.failed(None, "bad_input", "x") == {"type": "failed", "id": None, "kind": "bad_input",
                                                       "message": "x"}
    assert messages.step(1, 2, 3, 20) == {"type": "step", "id": 1, "image": 2, "step": 3, "steps": 20}
