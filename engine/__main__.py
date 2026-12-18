"""`python -m engine`: the engine's start (protocol.md, "The start")."""
import os
import sys

# Before any other import: everything a library prints (a warning, a progress
# bar) goes to the log, at the level of the process too, so that nothing can
# ever be written among the messages.
sys.stdout.flush()
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
sys.stdout = sys.stderr

import argparse  # noqa: E402
import traceback  # noqa: E402

from . import PROTOCOL_VERSION, environment, messages  # noqa: E402
from .channel import Channel, open_out  # noqa: E402

# Why the process ended, for the app's log; the `fatal` message says it to the user.
EXIT_USAGE = 2
EXIT_ENVIRONMENT = 3
EXIT_DEVICE = 4
EXIT_INTERNAL = 5


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m engine", description="The image engine of ImageGenerator.")
    parser.add_argument("--device", required=True, help="what to compute on: cuda, cpu")
    parser.add_argument("--channel-fd", type=int, help="the descriptor the messages are written to")
    parser.add_argument("--channel-handle", type=int, help="the same, as a Windows handle")
    parser.add_argument("--pins", action="append", default=[],
                        help="a file of pinned versions the engine's packages must be at (may be given again)")
    args = parser.parse_args()
    try:
        channel = Channel(open_out(args.channel_fd, args.channel_handle))
    except OSError as e:
        print(f"engine: the channel cannot be opened: {e}", flush=True)
        return EXIT_USAGE

    print(f"Engine starting: protocol {PROTOCOL_VERSION}, Python {sys.version.split()[0]}, "
          f"device {args.device}", flush=True)
    if not args.pins:
        print("No pins file given: the packages' versions are not checked.", flush=True)
    elif wrong := environment.check(args.pins):
        message = ("The Python packages are not the ones this version of the app was made with: "
                   + "; ".join(wrong) + ".")
        print(message, flush=True)
        channel.send(messages.fatal(messages.FATAL_ENVIRONMENT, message))
        return EXIT_ENVIRONMENT

    try:
        import diffusers
        import safetensors
        import torch
        import transformers

        from . import device as devices
        from .server import Server

        # The log is a file: no progress bar drawn over itself in it, and no
        # advice about how a model could have been loaded.
        diffusers.utils.logging.disable_progress_bar()
        diffusers.utils.logging.set_verbosity_error()
        transformers.utils.logging.disable_progress_bar()
        transformers.utils.logging.set_verbosity_error()

        try:
            device = devices.find(args.device)
        except devices.DeviceMissing as e:
            print(str(e), flush=True)
            channel.send(messages.fatal(messages.FATAL_DEVICE, str(e)))
            return EXIT_DEVICE
        server = Server(channel, device)
        # Read from now on: the app closing its end stops the engine whatever
        # it is doing. Requests wait in line.
        server.start_reading()
        versions = {"python": sys.version.split()[0], "torch": torch.__version__,
                    "diffusers": diffusers.__version__, "transformers": transformers.__version__,
                    "safetensors": safetensors.__version__}
        described = devices.describe(device)
        print(f"Engine ready: {versions}, {described}", flush=True)
        channel.send(messages.ready(versions, described))
        server.serve()
    except Exception as e:
        traceback.print_exc()
        channel.send(messages.fatal(messages.FATAL_INTERNAL, f"{type(e).__name__}: {e}"))
        return EXIT_INTERNAL
    return 0


if __name__ == "__main__":
    sys.exit(main())
