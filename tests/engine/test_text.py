"""The encoded texts a loaded model keeps between two runs (text.encode_all)."""
import pytest
import toy
import torch

from engine import messages, model, text


def chunks(*words: int, second: bool = False) -> tuple[messages.Chunk, ...]:
    c = toy.chunk(words, second)
    return (messages.Chunk(tuple(c["ids"]), tuple(c["weights"]), tuple(c["ids_2"]) if second else None),)


@pytest.fixture
def counted(monkeypatch):
    """How many times the encoders were made ready, and each text encoded."""
    seen = {"ready": 0, "encoded": []}
    ready, encode = text.encoders_ready, text.encode

    def counting_ready(m):
        seen["ready"] += 1
        return ready(m)

    def counting_encode(m, c):
        seen["encoded"].append(c)
        return encode(m, c)

    monkeypatch.setattr(text, "encoders_ready", counting_ready)
    monkeypatch.setattr(text, "encode", counting_encode)
    return seen


def load(folder: str) -> model.Model:
    return model.load(folder, torch.device("cpu"), lambda: None)


@torch.inference_mode()
def test_a_text_is_encoded_once(toy_sdxl, counted):
    loaded = load(toy_sdxl)
    prompt, negative = chunks(5, 6, second=True), chunks(second=True)
    first, new = text.encode_all(loaded, [prompt, negative])
    assert new == 2 and counted["ready"] == 1 and counted["encoded"] == [prompt, negative]

    # The same run again: the encoders are not asked for, the tensors are the same ones.
    again, new = text.encode_all(loaded, [prompt, negative])
    assert new == 0 and counted["ready"] == 1 and len(counted["encoded"]) == 2
    assert again[0] is first[0] and again[1] is first[1]
    assert again[0].pooled is not None

    # Another prompt, the same negative: one text encoded.
    other = chunks(9, second=True)
    changed, new = text.encode_all(loaded, [other, negative])
    assert new == 1 and counted["ready"] == 2 and counted["encoded"][-1] == other
    assert changed[1] is first[1] and not torch.equal(changed[0].hidden, first[0].hidden)

    # What is kept is what an encoding gives, bit for bit.
    fresh = text.encode(loaded, prompt)
    assert torch.equal(fresh.hidden, first[0].hidden) and torch.equal(fresh.pooled, first[0].pooled)


@torch.inference_mode()
def test_the_same_text_twice_in_a_run_and_a_prompt_alone(toy_sd15, counted):
    loaded = load(toy_sd15)
    same = chunks(5)
    out, new = text.encode_all(loaded, [same, same])
    assert new == 1 and out[0] is out[1] and len(counted["encoded"]) == 1
    out, new = text.encode_all(loaded, [chunks(6)])
    assert new == 1 and len(out) == 1
    # The second encoder's ids are part of what a text is.
    assert chunks(5) != chunks(5, second=True)


@torch.inference_mode()
def test_the_texts_used_last_are_kept(toy_sd15, counted):
    loaded = load(toy_sd15)
    first = chunks(100)
    text.encode_all(loaded, [first])
    for word in range(101, 100 + text.KEPT):
        text.encode_all(loaded, [chunks(word)])
    assert len(loaded.texts) == text.KEPT
    text.encode_all(loaded, [first])                 # used again: now the newest
    text.encode_all(loaded, [chunks(200)])           # one more than is kept
    assert len(loaded.texts) == text.KEPT
    assert first in loaded.texts and chunks(101) not in loaded.texts
    before = len(counted["encoded"])
    text.encode_all(loaded, [chunks(101)])
    assert len(counted["encoded"]) == before + 1     # the one pushed out is encoded again


@torch.inference_mode()
def test_a_model_loaded_again_has_nothing_kept(toy_sd15, counted):
    loaded = load(toy_sd15)
    text.encode_all(loaded, [chunks(5)])
    again = load(toy_sd15)
    assert not again.texts
    assert text.encode_all(again, [chunks(5)])[1] == 1


def test_a_text_that_is_refused_keeps_nothing(toy_sd15, counted):
    loaded = load(toy_sd15)
    weighted = (messages.Chunk(chunks(5)[0].ids, (1.2,) * 77),)
    with pytest.raises(text.BadInput):
        text.encode_all(loaded, [chunks(5), weighted])
    assert not loaded.texts and counted["ready"] == 0
