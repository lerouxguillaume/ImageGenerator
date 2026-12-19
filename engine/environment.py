"""The check of the engine's packages against the app's pins, made before any
of them is imported. An engine on other versions is one nobody tested: it
refuses to start, and the app shows why (protocol.md, "The start"). No torch
here.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from importlib import metadata

# What the engine itself imports. Every one must be pinned by a file given
# with --pins (scripts/requirements_import.txt and its constraints file).
PACKAGES = ("torch", "torchvision", "diffusers", "transformers", "peft", "spandrel", "safetensors", "accelerate",
            "numpy")

_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)")


def _name(package: str) -> str:
    return re.sub(r"[-_.]+", "-", package).lower()


def parse_pins(text: str) -> dict[str, str]:
    """The exact pins of a requirements or constraints file: {name: version}.
    A line that is not `name==version` (a comment, an option, a range) is no pin."""
    pins = {}
    for line in text.splitlines():
        if found := _PIN.match(line.strip()):
            pins[_name(found.group(1))] = found.group(2)
    return pins


def _public(version: str) -> str:
    """Without the build's own part: "2.15.0+cu132" is the pin "2.15.0" (the
    CUDA build of the same torch, which pip itself takes for it)."""
    return version.split("+", 1)[0]


def installed_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def mismatches(pins: dict[str, str], installed: Callable[[str], str | None] = installed_version,
               packages: Iterable[str] = PACKAGES) -> list[str]:
    """What is wrong, one sentence per package; empty when the engine's
    packages are the pinned ones."""
    wrong = []
    for package in packages:
        pinned = pins.get(_name(package))
        have = installed(package)
        if pinned is None:
            wrong.append(f"{package} is not pinned by the app's files")
        elif have is None:
            wrong.append(f"{package} is not installed ({pinned} is needed)")
        elif _public(have) != _public(pinned):
            wrong.append(f"{package} is {have}, not {pinned}")
    return wrong


def check(pin_files: Iterable[str]) -> list[str]:
    """mismatches() against the pins of these files; a file that cannot be
    read is itself what is wrong."""
    pins: dict[str, str] = {}
    for path in pin_files:
        try:
            with open(path, encoding="utf-8") as f:
                pins.update(parse_pins(f.read()))
        except OSError as e:
            return [f"the pins file {path} cannot be read ({e.strerror or e})"]
    return mismatches(pins)
