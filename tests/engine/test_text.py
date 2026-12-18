"""The weights of a prompt (text.encode), and the encoded texts a loaded model
keeps between two runs (text.encode_all)."""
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


def test_a_text_that_is_refused_is_not_kept(toy_sd15, counted):
    loaded = load(toy_sd15)
    outside = chunks(49000)
    with pytest.raises(text.BadInput):
        text.encode_all(loaded, [chunks(5), outside])
    assert outside not in loaded.texts and chunks(5) in loaded.texts


def weighted(plain: tuple[messages.Chunk, ...], weights: dict[int, float]) -> tuple[messages.Chunk, ...]:
    """The same chunk with the weight of some of its positions changed."""
    values = list(plain[0].weights)
    for position, weight in weights.items():
        values[position] = weight
    return (messages.Chunk(plain[0].ids, tuple(values), plain[0].ids_2),)


@torch.inference_mode()
def test_a_weight_multiplies_its_token(toy_sd15):
    loaded = load(toy_sd15)
    plain = chunks(5, 6, 7)
    base = text.encode(loaded, plain).hidden
    # Weights of 1 change no bit of what the encoder gives.
    ids = torch.tensor([plain[0].ids])
    raw = loaded.text_encoder(input_ids=ids, output_hidden_states=True).hidden_states[-2]
    assert torch.equal(base, text._final_norm(loaded.text_encoder)(raw))
    heavy = text.encode(loaded, weighted(plain, {1: 1.3, 3: 0.5})).hidden
    scale = torch.ones(77)
    scale[1], scale[3] = 1.3, 0.5
    assert torch.equal(heavy, (base.float() * scale[None, :, None]).to(base.dtype))
    # Only those two positions moved: nothing is corrected around them.
    moved = (heavy != base).any(dim=-1)[0].nonzero().flatten().tolist()
    assert moved == [1, 3]
    # A weight of 0 leaves nothing of the token.
    assert not text.encode(loaded, weighted(plain, {2: 0.0})).hidden[0, 2].any()


@torch.inference_mode()
def test_a_weight_on_sdxl_is_on_both_encoders_and_not_on_the_pooled_text(toy_sdxl):
    loaded = load(toy_sdxl)
    plain = chunks(5, 6, second=True)
    base, heavy = text.encode(loaded, plain), text.encode(loaded, weighted(plain, {2: 1.5}))
    first_dim = loaded.text_encoder.config.hidden_size
    for half in (slice(0, first_dim), slice(first_dim, None)):
        assert base.hidden[0, 2, half].any()
        assert torch.equal(heavy.hidden[0, 2, half], (base.hidden[0, 2, half].float() * 1.5).to(base.hidden.dtype))
    assert torch.equal(heavy.hidden[0, :2], base.hidden[0, :2]) and torch.equal(heavy.hidden[0, 3:], base.hidden[0, 3:])
    assert torch.equal(heavy.pooled, base.pooled)


@torch.inference_mode()
def test_each_chunk_has_its_own_weights(toy_sd15):
    loaded = load(toy_sd15)
    one, two = chunks(5), chunks(6)
    base = text.encode(loaded, one + two).hidden
    heavy = text.encode(loaded, one + weighted(two, {1: 2.0})).hidden
    assert torch.equal(heavy[0, :77], base[0, :77])
    assert torch.equal(heavy[0, 77 + 1], base[0, 77 + 1] * 2.0)


@torch.inference_mode()
def test_a_weight_is_part_of_what_a_text_is(toy_sd15, counted):
    loaded = load(toy_sd15)
    plain = chunks(5)
    heavy = weighted(plain, {1: 1.2})
    out, new = text.encode_all(loaded, [plain, heavy])
    assert new == 2 and not torch.equal(out[0].hidden, out[1].hidden)
    assert text.encode_all(loaded, [heavy])[0][0] is out[1]
