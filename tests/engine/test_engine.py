"""The engine as a process, on toy models: its start, a model loaded and
released, jobs, a cancel, what it refuses, and its end."""
import base64
import os
import time

import harness
import numpy as np
import pytest
import toy

from engine import PROTOCOL_VERSION


def size(path: str) -> int:
    return os.path.getsize(path)


def pixels(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def test_ready_says_what_runs(engine):
    ready = engine.ready
    assert ready["protocol"] == PROTOCOL_VERSION
    assert set(ready["versions"]) == {"python", "torch", "diffusers", "transformers", "safetensors"}
    assert ready["device"]["kind"] == "cpu"
    assert engine.stdout == []          # nothing is ever written among the messages' neighbours


def test_a_model_is_loaded_once(engine, ids, toy_sd15):
    first = engine.request({"type": "load", "id": ids(), "model_dir": toy_sd15})
    assert harness.kinds(first) == ["stage", "done"] and first[0]["stage"] == "loading_model"
    assert first[-1]["stopped"] is False
    again = engine.request({"type": "load", "id": ids(), "model_dir": os.path.join(toy_sd15, ".")})
    assert harness.kinds(again) == ["done"]


def test_a_job_makes_its_image(engine, ids, toy_sd15, tmp_path):
    job = toy.job(ids(), toy_sd15, str(tmp_path), width=64, height=96, steps=4)
    answer = engine.request(job)
    assert [m.get("stage") for m in answer if m["type"] == "stage"] == [
        "encoding_text", "denoising", "decoding_image"]
    assert [(m["image"], m["step"], m["steps"]) for m in answer if m["type"] == "step"] == [
        (1, 1, 4), (1, 2, 4), (1, 3, 4), (1, 4, 4)]
    image = next(m for m in answer if m["type"] == "image")
    assert (image["image"], image["width"], image["height"]) == (1, 64, 96)
    assert image["path"] == job["images"][0]["output"]
    assert size(image["path"]) == 64 * 96 * 3
    assert not os.path.exists(image["path"] + ".tmp")
    assert answer[-1] == {"type": "done", "id": job["id"], "stopped": False, "images": 1, "skipped": 0}
    assert all(m["id"] == job["id"] for m in answer)


def test_the_image_is_the_noises(engine, ids, toy_sd15, tmp_path):
    def made(seed: int, **changes) -> bytes:
        job = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(seed,), **changes)
        assert engine.request(job)[-1]["images"] == 1
        return pixels(job["images"][0]["output"])

    first = made(7)
    assert made(7) == first                       # the engine draws nothing itself
    assert made(8) != first
    assert made(7, guidance=3.0, negative_guidance=3.0) != first
    assert made(7, cfg_rescale=0.7) != first
    assert made(7, prompt=[toy.chunk((9, 10))]) != first
    assert made(7, negative=[toy.chunk((9,))]) != first
    # Each sampler and each schedule is its own image.
    made_by = {(sampler, schedule): made(7, sampler=sampler, schedule=schedule)
               for sampler in ("dpmpp_2m", "euler", "euler_a", "lcm")
               for schedule in ("karras", "normal", "sgm_uniform")}
    assert made_by[("dpmpp_2m", "karras")] == first and len(set(made_by.values())) == 12
    # The noise a sampler adds at its steps is the app's too: the same gives
    # the same image, another gives another, and DPM++ 2M reads none.
    for sampler in ("euler_a", "lcm"):
        assert made(7, sampler=sampler) == made_by[(sampler, "karras")]
        assert made(7, sampler=sampler, step_seed=1) != made_by[(sampler, "karras")]
    # One step is the last one: no noise is added, and none is sent.
    assert made(7, sampler="lcm", steps=1) == made(7, sampler="lcm", steps=1, step_seed=1)
    # A weight on a word of the prompt, or of the negative, is another image.
    heavier = toy.chunk()
    heavier["weights"][1] = 1.3
    assert made(7, prompt=[heavier]) != first
    assert made(7, negative=[heavier]) != first


def test_a_job_with_loras(engine, ids, toy_sd15, tmp_path):
    import torch
    from safetensors.torch import save_file

    def lora_file(name: str, seed: int) -> str:
        # An attention of the toy UNet (64 wide) and a layer of its text encoder (32).
        made = torch.Generator().manual_seed(seed)
        tensors = {}
        for layer, width in (("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q", 64),
                             ("lora_te_text_model_encoder_layers_0_self_attn_q_proj", 32)):
            tensors[f"{layer}.lora_down.weight"] = torch.randn(2, width, generator=made) * 0.3
            tensors[f"{layer}.lora_up.weight"] = torch.randn(width, 2, generator=made) * 0.3
        path = str(tmp_path / name)
        save_file(tensors, path)
        return path

    def made(*loras) -> tuple[bytes, list]:
        job = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(7,),
                      loras=[{"path": path, "strength": strength} for path, strength in loras])
        answer = engine.request(job)
        assert answer[-1].get("images") == 1, answer
        return pixels(job["images"][0]["output"]), [m["stage"] for m in answer if m["type"] == "stage"]

    first, second = lora_file("a.safetensors", 1), lora_file("b.safetensors", 2)
    plain, stages = made()
    assert "applying_loras" not in stages
    with_one, stages = made((first, 1.0))
    # Said when the model's weights change, before the text is encoded.
    assert stages[:2] == ["applying_loras", "encoding_text"] and with_one != plain
    again, stages = made((first, 1.0))
    assert again == with_one and "applying_loras" not in stages
    assert made((first, 0.5))[0] not in (plain, with_one)
    both = made((first, 1.0), (second, 1.0))[0]
    assert both not in (plain, with_one) and both != made((second, 1.0))[0]
    # Whatever was fused before, the same LoRAs are the same image; and
    # without one, the first image, byte for byte.
    assert made((first, 1.0))[0] == with_one
    back, stages = made()
    assert back == plain and stages[0] == "applying_loras"

    # A file that is not a LoRA file refuses the run; the model stays, plain.
    not_one = tmp_path / "text.safetensors"
    not_one.write_text("this is not a safetensors file", encoding="utf-8")
    job = toy.job(ids(), toy_sd15, str(tmp_path), loras=[{"path": str(not_one), "strength": 1.0}])
    failed = engine.request(job)[-1]
    assert failed["type"] == "failed" and failed["kind"] == "bad_input"
    assert "text.safetensors could not be read" in failed["message"]
    assert made()[0] == plain


def test_an_edit_starts_from_its_source(engine, ids, toy_sd15, tmp_path):
    def source(seed: int, width: int = 64, height: int = 64) -> str:
        return toy.write_source(str(tmp_path / f"source_{seed}_{width}.rgb"), width, height, seed)

    def made(**changes) -> bytes:
        job = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(7,), steps=6, **changes)
        answer = engine.request(job)
        assert answer[-1].get("images") == 1, answer
        return pixels(job["images"][0]["output"])

    job = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(7, 8), steps=6, width=64, height=96,
                  source=source(1, 64, 96), start_step=4)
    answer = engine.request(job)
    # The source is read once, after the text, for all the images of the job.
    assert [m["stage"] for m in answer if m["type"] == "stage"] == [
        "encoding_text", "encoding_image", "denoising", "decoding_image", "denoising", "decoding_image"]
    # The steps said are the ones run.
    assert [(m["image"], m["step"], m["steps"]) for m in answer if m["type"] == "step"] == [
        (1, 1, 2), (1, 2, 2), (2, 1, 2), (2, 2, 2)]
    assert answer[-1]["images"] == 2
    assert size(job["images"][0]["output"]) == 64 * 96 * 3
    assert pixels(job["images"][0]["output"]) != pixels(job["images"][1]["output"])

    plain = made()
    edited = made(source=source(1), start_step=3)
    assert edited != plain
    assert made(source=source(1), start_step=3) == edited          # nothing is drawn while reading the image
    assert made(source=source(2), start_step=3) != edited          # the image counts
    assert made(source=source(1), start_step=5) != edited          # and where the run starts
    # A sampler that adds noise takes it for the steps it runs, and no more.
    noisy = made(source=source(1), start_step=3, sampler="euler_a")
    assert made(source=source(1), start_step=3, sampler="euler_a") == noisy
    assert made(source=source(1), start_step=3, sampler="euler_a", step_seed=1) != noisy
    job = toy.job(ids(), toy_sd15, str(tmp_path), steps=6, sampler="euler_a", source=source(1), start_step=3)
    toy.write_noise(job["images"][0]["noise"], 64, 64, 1, blocks=6)
    failed = engine.request(job)[-1]
    assert failed["kind"] == "bad_input" and "the noise of 2 steps" in failed["message"]

    # A source that is not the job's size, or not there, refuses the run.
    failed = engine.request(toy.job(ids(), toy_sd15, str(tmp_path), source=source(1, 128, 64), start_step=1))[-1]
    assert failed["kind"] == "bad_input" and "24576 bytes, not the 12288 of a 64 x 64 image" in failed["message"]
    failed = engine.request(toy.job(ids(), toy_sd15, str(tmp_path), source=str(tmp_path / "none.rgb"),
                                    start_step=1))[-1]
    assert failed["kind"] == "bad_input" and "none.rgb" in failed["message"]
    assert made() == plain


def test_an_sdxl_edit(engine, ids, toy_sdxl, toy_sd15, tmp_path):
    job = toy.job(ids(), toy_sdxl, str(tmp_path), family="sdxl", steps=4,
                  source=toy.write_source(str(tmp_path / "source.rgb"), 64, 64, 1), start_step=2)
    answer = engine.request(job)
    assert answer[-1].get("images") == 1, answer
    assert len([m for m in answer if m["type"] == "step"]) == 2
    assert harness.kinds(engine.request({"type": "load", "id": ids(), "model_dir": toy_sd15})) == ["stage", "done"]


def test_a_second_pass_at_a_larger_size(engine, ids, toy_sd15, tmp_path):
    def made(**changes) -> bytes:
        job = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(7,), **changes)
        answer = engine.request(job)
        assert answer[-1].get("images") == 1, answer
        return pixels(job["images"][0]["output"])

    job = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(7, 8), steps=3, hires=toy.hires("latent", 96, 128))
    answer = engine.request(job)
    assert [m["stage"] for m in answer if m["type"] == "stage"] == [
        "encoding_text", "denoising", "hires_denoising", "decoding_image",
        "denoising", "hires_denoising", "decoding_image"]
    # The steps of the two passes are counted together.
    assert [(m["image"], m["step"], m["steps"]) for m in answer if m["type"] == "step"][:5] == [
        (1, 1, 5), (1, 2, 5), (1, 3, 5), (1, 4, 5), (1, 5, 5)]
    # The image is the second pass's.
    image = next(m for m in answer if m["type"] == "image")
    assert (image["width"], image["height"]) == (96, 128) and size(image["path"]) == 96 * 128 * 3
    assert answer[-1]["images"] == 2

    plain = made()
    by_mode = {mode: made(hires=toy.hires(mode, 96, 96)) for mode in ("latent", "pixel")}
    assert len(by_mode["latent"]) == 96 * 96 * 3 and by_mode["latent"] != by_mode["pixel"]
    for mode, first in by_mode.items():
        assert made(hires=toy.hires(mode, 96, 96)) == first                    # nothing is drawn by the engine
        assert made(hires=toy.hires(mode, 96, 96), hires_seed=1) != first      # the pass's noise is the app's
        assert made(hires=toy.hires(mode, 96, 96, start_step=3)) != first      # and where it starts
        assert made(hires=toy.hires(mode, 96, 96, steps=6, start_step=3)) != first
        # A pass of another shape than the first: covered, what is over cut.
        assert len(made(hires=toy.hires(mode, 128, 96))) == 128 * 96 * 3
        # A sampler that adds noise takes it for the steps of each pass.
        noisy = made(sampler="euler_a", hires=toy.hires(mode, 96, 96))
        assert made(sampler="euler_a", hires=toy.hires(mode, 96, 96)) == noisy
        assert made(sampler="euler_a", hires=toy.hires(mode, 96, 96), step_seed=1) != noisy
    # The first pass is the one of the run without the second: turning it on
    # moves nothing of it (the same noise file, the same steps).
    assert made() == plain

    # The noise of the pass has the pass's size.
    job = toy.job(ids(), toy_sd15, str(tmp_path), hires=toy.hires("latent", 96, 96))
    toy.write_noise(job["images"][0]["hires_noise"], 64, 64, 1)
    failed = engine.request(job)[-1]
    assert failed["kind"] == "bad_input" and "256 values, not the 576 of a 96 x 96 image" in failed["message"]


def test_a_second_pass_after_an_upscaler(engine, ids, toy_sd15, tmp_path):
    upscaler = toy.make_upscaler(str(tmp_path / "toy_x2.safetensors"))

    def second(**changes) -> dict:
        return toy.hires("upscaler", 96, 96, upscaler=upscaler, **changes)

    job = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(7,), hires=second())
    answer = engine.request(job)
    # The upscaler has a stage of its own, before the pass's steps.
    assert [m["stage"] for m in answer if m["type"] == "stage"] == [
        "encoding_text", "denoising", "hires_upscaling", "hires_denoising", "decoding_image"]
    assert not [m for m in answer if m["type"] == "tile"]
    assert answer[-1].get("images") == 1, answer
    first = pixels(job["images"][0]["output"])
    assert len(first) == 96 * 96 * 3

    def made(**changes) -> bytes:
        again = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(7,), **changes)
        result = engine.request(again)
        assert result[-1].get("images") == 1, result
        return pixels(again["images"][0]["output"])

    assert made(hires=second()) == first
    # The upscaler counts: not the image of the plain resize, nor of another upscaler.
    assert made(hires=toy.hires("pixel", 96, 96)) != first
    other = toy.make_upscaler(str(tmp_path / "other_x2.safetensors"), seed=5)
    assert made(hires=toy.hires("upscaler", 96, 96, upscaler=other)) != first
    # Its result, 128 here, is reduced to a pass of another shape too, and enlarged to a larger one.
    assert len(made(hires=toy.hires("upscaler", 128, 96, upscaler=upscaler))) == 128 * 96 * 3
    assert len(made(hires=toy.hires("upscaler", 192, 192, upscaler=upscaler))) == 192 * 192 * 3
    # In several tiles.
    assert len(made(hires=second(tile=40, overlap=8))) == 96 * 96 * 3

    # An upscaler that cannot be used fails the job, in the upscaler's words.
    failed = engine.request(toy.job(ids(), toy_sd15, str(tmp_path), hires=second(scale=4) | {
        "resize_width": 96, "resize_height": 96, "left": 0, "top": 0}))[-1]
    assert failed["type"] == "failed" and failed["kind"] == "bad_input"
    assert "enlarges 2 times and its description says 4" in failed["message"]
    missing = toy.hires("upscaler", 96, 96, upscaler=str(tmp_path / "none.safetensors"))
    failed = engine.request(toy.job(ids(), toy_sd15, str(tmp_path), hires=missing))[-1]
    assert failed["kind"] == "bad_input" and "could not be read" in failed["message"]
    # The model is still there, and the plain run still the plain run.
    after = engine.request(toy.job(ids(), toy_sd15, str(tmp_path)))
    assert "loading_model" not in [m.get("stage") for m in after] and after[-1]["images"] == 1


def test_an_sdxl_second_pass(engine, ids, toy_sdxl, toy_sd15, tmp_path):
    for mode in ("latent", "pixel"):
        job = toy.job(ids(), toy_sdxl, str(tmp_path), family="sdxl", hires=toy.hires(mode, 96, 96))
        answer = engine.request(job)
        assert answer[-1].get("images") == 1, answer
        assert size(job["images"][0]["output"]) == 96 * 96 * 3
    assert harness.kinds(engine.request({"type": "load", "id": ids(), "model_dir": toy_sd15})) == ["stage", "done"]


def test_guidance_one_does_not_run_the_negative_prompt(engine, ids, toy_sd15, tmp_path):
    def made(negative) -> bytes:
        job = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(3,), guidance=1.0, negative_guidance=1.0,
                      negative=[negative])
        assert engine.request(job)[-1]["images"] == 1
        return pixels(job["images"][0]["output"])

    assert made(toy.chunk()) == made(toy.chunk((11, 12)))


def test_several_images_and_chunks(engine, ids, toy_sd15, tmp_path):
    job = toy.job(ids(), toy_sd15, str(tmp_path), seeds=(1, 2, 3),
                  prompt=[toy.chunk((5,)), toy.chunk((6,))], negative=[toy.chunk(), toy.chunk()])
    answer = engine.request(job)
    assert [m["image"] for m in answer if m["type"] == "image"] == [1, 2, 3]
    assert answer[-1]["images"] == 3
    made = [pixels(i["output"]) for i in job["images"]]
    assert len(set(made)) == 3


def test_an_sdxl_job(engine, ids, toy_sdxl, toy_sd15, tmp_path):
    job = toy.job(ids(), toy_sdxl, str(tmp_path), family="sdxl", width=96, height=64)
    answer = engine.request(job)
    # Another model than the one loaded: it takes its place.
    assert answer[0]["type"] == "stage" and answer[0]["stage"] == "loading_model"
    assert answer[-1]["images"] == 1
    first = pixels(job["images"][0]["output"])
    assert len(first) == 96 * 64 * 3

    # The crop is part of what SDXL is told, and the second encoder's ids of what it reads.
    cropped = toy.job(ids(), toy_sdxl, str(tmp_path), family="sdxl", width=96, height=64, crop_top=8)
    assert engine.request(cropped)[-1]["images"] == 1
    assert pixels(cropped["images"][0]["output"]) != first

    no_second = toy.job(ids(), toy_sdxl, str(tmp_path), family="sdxl", prompt=[toy.chunk((5, 6, 7))])
    failed = engine.request(no_second)[-1]
    assert failed["type"] == "failed" and failed["kind"] == "bad_input"
    assert "second text encoder" in failed["message"]

    back = engine.request({"type": "load", "id": ids(), "model_dir": toy_sd15})
    assert harness.kinds(back) == ["stage", "done"]


def test_what_is_not_built_is_refused_before_the_load(engine, ids, toy_sdxl, tmp_path):
    for changes, part in (({"sampler": "ddim"}, "ddim"), ({"schedule": "exponential"}, "exponential")):
        answer = engine.request(toy.job(ids(), toy_sdxl, str(tmp_path), **changes))
        # No "loading_model": the model that is loaded is not the job's, and stays.
        assert harness.kinds(answer) == ["failed"]
        assert answer[0]["kind"] == "bad_input" and part in answer[0]["message"]


def test_a_request_that_cannot_be_read(engine, ids, toy_sd15, tmp_path):
    id = ids()
    unknown = engine.request(toy.job(id, toy_sd15, str(tmp_path), control={"strength": 1}))
    assert unknown == [{"type": "failed", "id": id, "kind": "bad_input",
                        "message": "job: this engine does not know \"control\""}]
    not_json = engine.request("this is not JSON")
    assert not_json[0]["id"] is None and not_json[0]["kind"] == "bad_input"
    # And the engine goes on.
    assert engine.request(toy.job(ids(), toy_sd15, str(tmp_path)))[-1]["images"] == 1


def test_a_model_that_cannot_be_loaded(engine, ids, toy_sd15, tmp_path):
    missing = engine.request({"type": "load", "id": ids(), "model_dir": str(tmp_path / "none")})[-1]
    assert missing["kind"] == "model_load" and "not found" in missing["message"]

    old = tmp_path / "old"
    old.mkdir()
    (old / "model.json").write_text('{"type": "sd15"}', encoding="utf-8")
    earlier = engine.request({"type": "load", "id": ids(), "model_dir": str(old)})[-1]
    assert earlier["kind"] == "model_load" and "import its file again" in earlier["message"]
    # Refused on what the folder says: the model that was loaded is kept.
    assert harness.kinds(engine.request({"type": "load", "id": ids(), "model_dir": toy_sd15})) == ["done"]

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "model.json").write_text(
        open(os.path.join(toy_sd15, "model.json"), encoding="utf-8").read(), encoding="utf-8")
    no_parts = engine.request({"type": "load", "id": ids(), "model_dir": str(broken)})[-1]
    assert no_parts["kind"] == "model_load" and "unet" in no_parts["message"]
    # Its files failed once the loaded model had gone: nothing is loaded.
    assert harness.kinds(engine.request({"type": "load", "id": ids(), "model_dir": toy_sd15})) == ["stage", "done"]


def test_a_noise_file_of_another_size(engine, ids, toy_sd15, tmp_path):
    job = toy.job(ids(), toy_sd15, str(tmp_path), width=64, height=64)
    toy.write_noise(job["images"][0]["noise"], 128, 64, 1)
    failed = engine.request(job)[-1]
    assert failed["kind"] == "bad_input" and "512 values, not the 256" in failed["message"]
    # A sampler that adds noise at its steps: the starting noise alone is not enough,
    # and the file of such a run is too much for a sampler that adds none.
    job = toy.job(ids(), toy_sd15, str(tmp_path), sampler="euler_a")
    toy.write_noise(job["images"][0]["noise"], 64, 64, 1)
    failed = engine.request(job)[-1]
    assert failed["kind"] == "bad_input" and "256 values, not the 768" in failed["message"]
    assert "the noise of 2 steps" in failed["message"]
    job = toy.job(ids(), toy_sd15, str(tmp_path))
    toy.write_noise(job["images"][0]["noise"], 64, 64, 1, blocks=3)
    assert "768 values, not the 256" in engine.request(job)[-1]["message"]
    job = toy.job(ids(), toy_sd15, str(tmp_path))
    os.remove(job["images"][0]["noise"])
    assert engine.request(job)[-1]["kind"] == "bad_input"


def test_a_token_outside_the_vocabulary(engine, ids, toy_sd15, tmp_path):
    failed = engine.request(toy.job(ids(), toy_sd15, str(tmp_path), prompt=[toy.chunk((49000,))]))[-1]
    assert failed["kind"] == "bad_input" and "vocabulary" in failed["message"]


def test_a_cancel_stops_between_two_steps_and_the_beat_goes_on(engine, ids, toy_sd15, tmp_path):
    job = toy.job(ids(), toy_sd15, str(tmp_path), steps=1000, seeds=(1, 2))
    engine.send(job)
    seen = engine.until("step")
    # A request in hand: a beat about every second, whatever the engine computes.
    seen += engine.until("beat", timeout=10)
    engine.send({"type": "cancel", "id": job["id"]})
    started = time.monotonic()
    seen += engine.until("done", timeout=20)
    assert time.monotonic() - started < 10
    assert seen[-1] == {"type": "done", "id": job["id"], "stopped": True}
    assert not [m for m in seen if m["type"] == "image"]
    assert not os.path.exists(job["images"][0]["output"])
    # The model is still there for the next job.
    after = engine.request(toy.job(ids(), toy_sd15, str(tmp_path)))
    assert "loading_model" not in [m.get("stage") for m in after] and after[-1]["images"] == 1


def test_a_cancel_that_comes_before_its_job(engine, ids, toy_sd15, tmp_path):
    job = toy.job(ids(), toy_sd15, str(tmp_path), steps=1000)
    engine.send({"type": "cancel", "id": job["id"]})
    assert engine.request(job) == [{"type": "done", "id": job["id"], "stopped": True}]
    # A cancel of a request that is over stops nothing after it.
    engine.send({"type": "cancel", "id": job["id"]})
    assert engine.request(toy.job(ids(), toy_sd15, str(tmp_path)))[-1]["images"] == 1


def test_an_image_that_is_not_numbers_is_skipped(engine, ids, toy_nan, toy_sd15, tmp_path):
    job = toy.job(ids(), toy_nan, str(tmp_path), seeds=(1, 2))
    answer = engine.request(job)
    skipped = [m for m in answer if m["type"] == "skipped"]
    assert [(m["image"], m["part"]) for m in skipped] == [(1, "unet"), (2, "unet")]
    assert "step 1" in skipped[0]["message"]
    assert answer[-1] == {"type": "done", "id": job["id"], "stopped": False, "images": 0, "skipped": 2}
    assert not os.path.exists(job["images"][0]["output"])
    assert engine.request(toy.job(ids(), toy_sd15, str(tmp_path)))[-1]["images"] == 1


def test_release_lets_the_model_go(engine, ids, toy_sd15, tmp_path):
    released = engine.request({"type": "release", "id": ids()})
    assert harness.kinds(released) == ["done"]
    assert {"reserved_mb", "free_mb", "total_mb"} <= set(released[0])
    after = engine.request(toy.job(ids(), toy_sd15, str(tmp_path)))
    assert after[0]["stage"] == "loading_model" and after[-1]["images"] == 1


# ── Starts and ends: an engine of its own each ───────────────────────────────

def test_the_engine_ends_when_its_input_closes_even_at_work(toy_sd15, tmp_path):
    engine = harness.Engine()
    assert engine.until(("ready", "fatal"), timeout=120)[-1]["type"] == "ready"
    engine.send(toy.job(1, toy_sd15, str(tmp_path), steps=1000))
    engine.until("step")
    started = time.monotonic()
    assert engine.close() == 0
    assert time.monotonic() - started < 10
    assert engine.next(timeout=5) is None


def write_pins(path, **changes) -> str:
    from engine import environment
    versions = {p: environment.installed_version(p) for p in environment.PACKAGES} | changes
    path.write_text("".join(f"{p}=={v}\n" for p, v in versions.items()), encoding="utf-8")
    return str(path)


def test_the_pinned_packages_start(tmp_path):
    engine = harness.Engine("--pins", write_pins(tmp_path / "pins.txt"))
    assert engine.until(("ready", "fatal"), timeout=120)[-1]["type"] == "ready"
    assert engine.close() == 0


def test_other_packages_than_the_pinned_ones_do_not_start(tmp_path):
    engine = harness.Engine("--pins", write_pins(tmp_path / "pins.txt", diffusers="0.1.0"))
    fatal = engine.until(("ready", "fatal"), timeout=120)[-1]
    assert fatal["type"] == "fatal" and fatal["kind"] == "environment"
    assert "diffusers is " in fatal["message"] and "not 0.1.0" in fatal["message"]
    assert engine.next(timeout=20) is None
    assert engine.process.wait(timeout=20) == 3


def test_a_device_that_is_not_there():
    engine = harness.Engine(device="quantum")
    fatal = engine.until(("ready", "fatal"), timeout=120)[-1]
    assert fatal["type"] == "fatal" and fatal["kind"] == "device"
    assert engine.process.wait(timeout=20) == 4


def test_no_channel_is_a_usage_error():
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-m", "engine", "--device", "cpu"], cwd=harness.ROOT,
                          capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
    assert done.returncode == 2 and done.stdout == b""
    assert b"channel" in done.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


def test_the_image_forming(engine, ids, toy_sd15, tmp_path):
    def latents(job: dict) -> list:
        answer = engine.request(job)
        assert answer[-1].get("images") == 1, answer
        out = []
        for m in answer:
            if m["type"] != "step":
                continue
            assert ("latent" in m) == job["preview"]
            if "latent" in m:
                values = np.frombuffer(base64.b64decode(m["latent"]), dtype="<f2")
                assert values.size == 4 * m["latent_width"] * m["latent_height"]
                out.append((m["latent_width"], m["latent_height"], values))
        return out

    # Not asked: the step messages are those of before.
    assert latents(toy.job(ids(), toy_sd15, str(tmp_path), width=64, height=96, steps=4)) == []
    job = toy.job(ids(), toy_sd15, str(tmp_path), width=64, height=96, steps=4, preview=True)
    seen = latents(job)
    # One at each step, of the run's size in cells, numbers all, and not the same twice.
    assert [(w, h) for w, h, _ in seen] == [(8, 12)] * 4
    assert all(np.isfinite(v).all() for _, _, v in seen)
    assert not np.array_equal(seen[0][2], seen[3][2])
    # Asking changes nothing of the image, and the same run says the same.
    made = pixels(job["images"][0]["output"])
    plain = toy.job(ids(), toy_sd15, str(tmp_path), width=64, height=96, steps=4)
    assert engine.request(plain)[-1]["images"] == 1 and pixels(plain["images"][0]["output"]) == made
    again = latents(toy.job(ids(), toy_sd15, str(tmp_path), width=64, height=96, steps=4, preview=True))
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(seen, again, strict=True))
    # A second pass is seen at its own size.
    twice = latents(toy.job(ids(), toy_sd15, str(tmp_path), hires=toy.hires("latent", 96, 96), preview=True))
    assert [(w, h) for w, h, _ in twice] == [(8, 8)] * 3 + [(12, 12)] * 2
