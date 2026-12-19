"""A fake engine for the tests of the app's client (tests/domain/engine_tests.cpp):
it speaks the protocol as its scenario tells it, and computes nothing. The
standard library only: any python3 runs it.

    python fake_engine.py SCENARIO --channel-fd N | --channel-handle H

Scenarios:
    normal             answers every request; a job sends its stages, a step
                       every 20 ms and an image per entry of "images", whose
                       pixels it writes when the output's folder can be written
                       in (all 128; with a "source", an Edit, that file's own
                       bytes, after an "encoding_image" stage, and only the
                       steps from "start_step" are run; with a "hires", its
                       steps follow each image's after a "hires_denoising"
                       stage and the image has its size); an image of seed
                       666, or below 0, is skipped
                       an upscale sends a tile every 20 ms and writes an
                       image `scale` times the size, all 128; a model whose
                       name has "x2" is taken to enlarge 2 times, and refused
                       (bad_input) when the request says another scale
    short_image        as normal, the pixels' file too short
    version            ready with a protocol version nobody speaks
    fatal              the packages refused: fatal "environment", exit 3
    fatal_internal     fatal "internal", exit 5
    exits              ends before any message, exit 9
    silent             never says ready
    not_ready          its first message is not ready
    crash_on_job       a job: one step, then the process ends, exit 7
    hang_on_job        a job: one step, then nothing more, not even a beat
    deaf               a job never ends and no cancel is heard; the beat goes on
    fail:KIND          a job fails with that kind
    garbage            a job: a line that is not a message, then as normal
    crash_once:FILE    crash_on_job the first time (FILE is made), normal after
"""
import base64
import json
import os
import queue
import sys
import threading
import time

BEAT_SECONDS = 0.05


def main() -> int:
    scenario = sys.argv[1]
    flag, number = sys.argv[2], int(sys.argv[3])
    if flag == "--channel-handle":
        import msvcrt
        number = msvcrt.open_osfhandle(number, 0)
    out = os.fdopen(number, "wb", buffering=0)
    lock = threading.Lock()

    def send(message: dict) -> None:
        with lock:
            out.write((json.dumps(message, ensure_ascii=True) + "\n").encode("ascii"))

    # A line of log with an accent, and one on stdout: neither is a message.
    print("fake engine: prêt, scénario " + scenario, file=sys.stderr, flush=True)
    print("a line on stdout", flush=True)

    if scenario.startswith("crash_once:"):
        marker = scenario.split(":", 1)[1]
        if os.path.exists(marker):
            scenario = "normal"
        else:
            open(marker, "w").close()
            scenario = "crash_on_job"

    if scenario == "exits":
        return 9
    if scenario == "silent":
        time.sleep(600)
        return 0
    if scenario == "fatal":
        send({"type": "fatal", "kind": "environment", "message": "The Python packages are not the app's: torch is 1.0."})
        return 3
    if scenario == "fatal_internal":
        send({"type": "fatal", "kind": "internal", "message": "ImportError: no torch"})
        return 5
    if scenario == "not_ready":
        send({"type": "beat"})
        time.sleep(600)
        return 0

    send({"type": "ready", "protocol": 99 if scenario == "version" else 7,
          "versions": {"python": "3.12.3", "torch": "2.15.0+fake"},
          "device": {"kind": "cpu", "name": "the processor", "memory_mb": 0, "runtime": ""}})

    requests: queue.Queue = queue.Queue()
    cancelled: set[int] = set()
    busy = threading.Event()
    beating = threading.Event()
    beating.set()

    def read() -> None:
        for raw in sys.stdin.buffer:
            message = json.loads(raw)
            if message["type"] == "cancel":
                if scenario != "deaf":
                    cancelled.add(message["id"])
                continue
            busy.set()
            requests.put(message)
        os._exit(0)

    def beat() -> None:
        while True:
            time.sleep(BEAT_SECONDS)
            if busy.is_set() and beating.is_set():
                send({"type": "beat"})

    threading.Thread(target=read, daemon=True).start()
    threading.Thread(target=beat, daemon=True).start()

    while True:
        request = requests.get()
        id, kind = request["id"], request["type"]
        if kind == "load":
            send({"type": "stage", "id": id, "stage": "loading_model"})
            send({"type": "done", "id": id, "stopped": False})
        elif kind == "release":
            send({"type": "done", "id": id, "stopped": False, "reserved_mb": 12, "free_mb": 11000, "total_mb": 12282})
        elif kind == "upscale":
            scale = request["scale"]
            if "x2" in os.path.basename(request["model"]) and scale != 2:
                send({"type": "failed", "id": id, "kind": "bad_input",
                      "message": "The upscaler enlarges 2 times and its description says %d." % scale})
                busy.clear()
                continue
            tiles = len(request["xs"]) * len(request["ys"])
            stopped = False
            for tile in range(1, tiles + 1):
                if id in cancelled:
                    stopped = True
                    break
                send({"type": "tile", "id": id, "tile": tile, "tiles": tiles})
                time.sleep(0.02)
            if stopped:
                send({"type": "done", "id": id, "stopped": True})
            else:
                width, height = request["width"] * scale, request["height"] * scale
                with open(request["output"], "wb") as f:
                    f.write(bytes([128]) * (width * height * 3 - (5 if scenario == "short_image" else 0)))
                send({"type": "image", "id": id, "image": 1, "path": request["output"],
                      "width": width, "height": height})
                send({"type": "done", "id": id, "stopped": False, "images": 1, "skipped": 0})
        elif kind == "job":
            if request["loras"]:
                send({"type": "stage", "id": id, "stage": "applying_loras"})
            send({"type": "stage", "id": id, "stage": "encoding_text"})
            if scenario.startswith("fail:"):
                send({"type": "failed", "id": id, "kind": scenario.split(":", 1)[1], "message": "The engine's own sentence."})
                busy.clear()
                continue
            if scenario == "garbage":
                with lock:
                    out.write(b"this is not a message\n")
                    out.write(b'{"type": "telepathy", "id": %d}\n' % id)
                send({"type": "step", "id": id + 1000, "image": 1, "step": 1, "steps": 1})
            stopped = False
            made = 0
            source = None
            if "source" in request:
                send({"type": "stage", "id": id, "stage": "encoding_image"})
                with open(request["source"], "rb") as f:
                    source = f.read()
            steps = request["steps"] - request["start_step"]
            hires = request.get("hires")
            first = steps
            if hires:
                steps += hires["steps"] - hires["start_step"]
            width, height = (hires["width"], hires["height"]) if hires else (request["width"], request["height"])
            for index, image in enumerate(request["images"], start=1):
                send({"type": "stage", "id": id, "stage": "denoising"})
                for step in range(1, steps + 1):
                    if id in cancelled:
                        stopped = True
                        break
                    if hires and step == first + 1:
                        if hires["mode"] == "upscaler":
                            send({"type": "stage", "id": id, "stage": "hires_upscaling"})
                        send({"type": "stage", "id": id, "stage": "hires_denoising"})
                    said = {"type": "step", "id": id, "image": index, "step": step, "steps": steps}
                    if request.get("preview"):
                        # Every value 1, then 2 in the second pass: the size
                        # of the pass the step is of.
                        second = bool(hires) and step > first
                        cells_w = (hires["width"] if second else request["width"]) // 8
                        cells_h = (hires["height"] if second else request["height"]) // 8
                        value = b"\x00\x40" if second else b"\x00\x3c"
                        said["latent"] = base64.b64encode(value * (4 * cells_w * cells_h)).decode("ascii")
                        said["latent_width"], said["latent_height"] = cells_w, cells_h
                    send(said)
                    if scenario == "crash_on_job":
                        sys.stderr.flush()
                        os._exit(7)
                    if scenario == "hang_on_job":
                        beating.clear()
                        time.sleep(600)
                    time.sleep(0.02)
                    while scenario == "deaf":
                        time.sleep(1)
                if stopped:
                    break
                if image["seed"] < 0 or image["seed"] == 666:
                    send({"type": "skipped", "id": id, "image": index, "part": "unet", "message": "not numbers"})
                    continue
                send({"type": "stage", "id": id, "stage": "decoding_image"})
                if os.access(os.path.dirname(image["output"]), os.W_OK):
                    size = width * height * 3
                    with open(image["output"], "wb") as f:
                        f.write(source if source is not None
                                else bytes([128]) * (size - 5 if scenario == "short_image" else size))
                send({"type": "image", "id": id, "image": index, "path": image["output"],
                      "width": width, "height": height})
                made += 1
            if stopped:
                send({"type": "done", "id": id, "stopped": True})
            else:
                send({"type": "done", "id": id, "stopped": False, "images": made,
                      "skipped": len(request["images"]) - made})
        busy.clear()


if __name__ == "__main__":
    sys.exit(main())
