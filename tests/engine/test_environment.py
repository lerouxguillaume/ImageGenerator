"""The check of the engine's packages against the pins (engine/environment.py)."""
from engine import environment

PINS = """
# a comment
torch==2.15.0
diffusers==0.43.0   # why
Transformers==5.27.0
safetensors==0.8.0
accelerate==1.16.0
onnx>=1.20
--extra-index-url https://example.invalid
"""


def test_only_exact_pins_are_read():
    pins = environment.parse_pins(PINS)
    assert pins["torch"] == "2.15.0" and pins["diffusers"] == "0.43.0"
    assert pins["transformers"] == "5.27.0"      # a name is read whatever its case
    assert "onnx" not in pins
    assert environment.parse_pins("huggingface_hub==2.6.0")["huggingface-hub"] == "2.6.0"


def have(**versions):
    return lambda package: versions.get(package)


def test_the_pinned_versions_are_no_mismatch():
    pins = {"torch": "2.15.0", "numpy": "2.4.4"}
    assert environment.mismatches(pins, have(torch="2.15.0", numpy="2.4.4"), ("torch", "numpy")) == []


def test_a_build_of_the_pinned_torch_is_that_torch():
    assert environment.mismatches({"torch": "2.15.0"}, have(torch="2.15.0+cu132"), ("torch",)) == []


def test_each_thing_wrong_is_said():
    pins = {"torch": "2.15.0", "diffusers": "0.43.0"}
    wrong = environment.mismatches(pins, have(torch="2.16.0+cu132"), ("torch", "diffusers", "numpy"))
    assert wrong == ["torch is 2.16.0+cu132, not 2.15.0", "diffusers is not installed (0.43.0 is needed)",
                     "numpy is not pinned by the app's files"]


def test_a_pins_file_that_is_not_there(tmp_path):
    wrong = environment.check([str(tmp_path / "none.txt")])
    assert len(wrong) == 1 and "cannot be read" in wrong[0]


def test_the_pins_of_several_files_count_together(tmp_path):
    first, second = tmp_path / "a.txt", tmp_path / "b.txt"
    first.write_text("torch==0.0.1\n", encoding="utf-8")
    second.write_text("numpy==0.0.1\n", encoding="utf-8")
    wrong = environment.check([str(first), str(second)])
    assert any(w.startswith("torch is ") for w in wrong)
    assert any(w.startswith("numpy is ") for w in wrong)
    assert "diffusers is not pinned by the app's files" in wrong
