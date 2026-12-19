"""An upscaler's original file (.pth, a pickle) to the .safetensors file the
engine reads. Run once, where the file is fetched (scripts/fetch_upscalers.sh):
the engine itself opens no pickle.

    python -m engine.convert.upscaler <file.pth> <file.safetensors>

The pickle is read with torch's weights_only: tensors and plain containers,
no code of the file is run. The result is checked by loading it as the engine
does.
"""
from __future__ import annotations

import os
import sys

# Where the weights are in a training's file: the averaged ones first.
_KEYS = ("params_ema", "params", "state_dict")


def convert(source: str, target: str) -> str:
    """Writes `target` and returns one line that says what it is."""
    import torch
    from safetensors.torch import save_file
    from spandrel import ImageModelDescriptor, ModelLoader

    held = torch.load(source, map_location="cpu", weights_only=True)
    for key in _KEYS:
        if isinstance(held, dict) and isinstance(held.get(key), dict):
            held = held[key]
            break
    if not isinstance(held, dict) or not held or not all(isinstance(v, torch.Tensor) for v in held.values()):
        raise RuntimeError(f"{os.path.basename(source)} does not hold the weights of one network.")
    weights = {name: tensor.contiguous() for name, tensor in held.items()}
    found = ModelLoader().load_from_state_dict(dict(weights))
    if not isinstance(found, ImageModelDescriptor):
        raise RuntimeError(f"{os.path.basename(source)} is not an upscaler of images.")
    temporary = target + ".part"
    save_file(weights, temporary)
    os.replace(temporary, target)
    return (f"{os.path.basename(target)}: {found.architecture.name}, x{found.scale}, "
            f"{sum(t.numel() for t in weights.values()) / 1e6:.1f} M weights")


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    print(convert(argv[1], argv[2]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
