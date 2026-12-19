# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`. Things that are
built but not checked yet are in `qa.md`.

An item says what is wrong, what is known (what was measured, what was ruled out, what
was not tried) and what to do. The story of how it was found, day by day, is not kept
here: it is in the commits. An item that is closed is removed.

## High Priority

Nothing open (QA pass 19 closed the last two).

## Medium Priority

- The engine outlives the app when the app is killed, and keeps its model on the card
  (2026-12-18, Linux, `build-cuda` at `a2a8ad9`, the window under Xephyr with an SDXL
  model loaded): after `kill` (SIGTERM) of the window's process, `python -m engine`
  was still alive 13 s later, its parent now process 1, sleeping, with 10.5 GB of
  the card; it ended at a `kill` of its own. On Windows an app that crashes or is
  ended from the task manager would leave 8 to 10 GB of the card taken.
  Known: its input (fd 0) was a socket and its channel a pipe; it also held the
  app's log file open, so it is given file descriptors of the app's it should not
  have. A `generate` command that ends normally stops its engine ("The app closed
  the engine's input: the engine ends").
  Not known: why the app's death did not close the engine's input (an end of it
  kept open by the engine itself, given with the other descriptors, is not ruled
  out); whether a normal close of the window leaves one. On Windows (2026-12-18,
  `b636ca6`) the `generate` command killed during an SDXL run left no engine: gone
  within 2 s, the card given back; an idle engine under the window was not tried
  there.
  To do: read what ends the engine (`engine::Client`, `Subprocess::startTalking`,
  the engine's reading loop), then a normal close and a kill of the window, the
  engine idle and during a run; which descriptors the engine is started with.
- The engine can refuse an image after all its steps: "The VAE gave values that are
  not numbers: this model's VAE does not hold in half precision" (2026-12-18, the
  card, `build-cuda` at `b9c4256`). Seen once in 14 SD 1.5 runs of the engine:
  `~/sd_models/engine/hassakuSD15_v13`, prompt "portrait of a woman in a red coat,
  standing in a snowy forest, soft light, detailed", negative "blurry, low quality",
  seed 42, 512 x 768, 20 steps, guidance 7, Euler a, Karras, `--no-config
  --no-boosters`. The ONNX path makes that image.
  Known: the same model makes its image with Euler a at 512 x 512, at 6 steps and
  with seed 43, and with the seven other sampler and schedule settings at seed 42;
  where Euler a makes an image on both paths they agree (mean 2 to 4 of 255), so
  the step and its noise are not the cause. The UNet's output is checked at each
  step, so the latent is made of numbers. Every VAE runs in fp16 by one constant
  of the import (`engine/convert/checkpoint.py`, `_VAE`), stored in fp32; the
  folder's `vae/config.json` has `"force_upcast": true`, diffusers' flag for a
  decode in fp32, which the engine, calling the VAE itself, does not read. That
  flag is also diffusers' default, so it is likely written for every checkpoint.
  fp32 costs SD 1.5 124 ms against 65 and 500 MB; SDXL 1.5 s against 285 ms, and a
  1536 decode no longer fits 12 GB. No SDXL image failed (18 made).
  A second case (2026-12-19, `build-cuda` at `c0dc5a8`): the same model, DPM++ 2M,
  Karras, seed 42, 512 x 768, 20 steps, guidance 7, prompt "a goblin girl standing
  in a forest, green skin, pointy ears, detailed illustration", with a LoRA cut for
  a check from `Warrior_Couture.safetensors` (its 36 projection and shortcut layers
  only, strength 1; not a file of the user's). The ONNX path makes that image.
  One of 13 SD 1.5 images of the engine that day; none of 2 on SDXL.
  Not known: the latent's values at the failure and where in the decoder the
  overflow starts; whether fp32 decodes it (not run); which precision the ONNX
  path's decoder runs in for this model; what the SDXL folder's flag says.
  Not decided (Guillaume, 2026-12-18: not convinced by the proposal, and no retry
  in fp32 after a failure, a workaround). Proposed: SD 1.5's VAE in fp32 as its
  configuration asks, SDXL left in fp16 until hires (step 5 of `roadmap_engine.md`),
  where fp32 with diffusers' tiled decode would be measured. To do first: the
  failed run again with the latent saved, decoded in fp16 and in fp32.
- LoCon LoRAs (convolution layers) are applied; what is not checked:
  - the values against a reference implementation (a PyTorch run with the same file);
    the three-part formula is only tested against the sum written out;
  - a LoCon in the plain form (kernel in `down`), and any SDXL LoCon: no such file at
    hand; the translation of the LDM resnet / sampler names has run in the domain
    tests only. The one file run is `Warrior_Couture.safetensors` (SD 1.5, LyCORIS
    three-part convolutions; 278 of 278 UNet layers, clean image, Linux and Windows).
  - Not explained, memory while a LoRA is merged (SDXL, 722 of 722 layers): on
    Windows the run peaks at 15.9 GB of private bytes for 10.6 GB of working set (QA
    pass 35b, G8, build `e0b9390`; the peak is at the end of the decode, 13.0 GB
    during the load). The time is no longer in question: 31.9 s for the run, 21.2 s
    of it loading the UNet with the LoRA (the merge 14.3 s), where pass 34 had 123 s
    and 61 s with 19.4 GB, before the merge went one tensor at a time. The base
    weights are freed before the session is built and the merged tensors not copied.
- After a GPU error the process leaves without releasing anything, the LLM library
  included (`OgaShutdown()` is not called on that exit): with an LLM that ran on the
  card, a crash at that exit was possible, ExitProcess running each DLL's own
  shutdown. Since 2026-12-13 that exit ends the process with TerminateProcess on
  Windows, which runs none (`main.cpp`, `releaseModelBeforeExit`); `generate
  --debug-gpu-error-exit` takes that exit without a GPU error. Not seen on Windows
  (`qa.md`); the item goes when it is. Beside it: the crash of 35b was in no log of
  the app; a filter of the app writes the `[CRASH]` line with its module and a
  minidump (`src/platform/CrashTrace`), which QA pass 40 did not see (fixed after it,
  `qa.md`).
- On a machine with Avast, an exe its Ransomware Shield does not know cannot write an
  image, and nothing tells the user why. Seen on the Windows machine on 2026-12-12 with
  the first `qt` build (`ee224e6`, in `image-generation-qt`): a generation runs to its
  end, then "Could not write the image file (check the output directory and free disk
  space)", from the window and from `generate`. The shield protects pictures and
  documents under the Desktop, where the share is, and refuses the rename
  `x.png.tmp` -> `x.png` of `platform::writeFileAtomic` with "access denied" (the same
  for `.jpg` and `.txt`; `.bin` and `.json` pass). Avast asks nothing, on screen or
  started through WMI; its `AvastSvc.log` has one `Rpc_AavmShowAntiRansomwareDialog ...
  finished with :0x44444444` line at the second of each refusal, and that is the only
  trace. Reproduced with a 30-line program in three folders, its runtime static or a
  DLL: not the folder, not our runtime. With the shield off the same runs write their
  image. Not known: why the daily app of `main` is let through (same code for this
  write; an exe Avast has known for long), why a second rename a few ms later passed
  in the test program, whether a new build of an allowed exe stays allowed. Ruled out
  as a fix, at Guillaume's word: trying the rename again (a workaround that hides the
  cause). To decide: what the app says when a write is refused with "access denied"
  (the message names the disk, not a protection), and whether the image should be
  written another way than a rename onto a picture's name.
- Recolour: a bright rim around a dark colour (QA pass 42, C5: a blue glow on the wall and
  the window beside a cloth made navy). The soft edge reaches past the stroke (8 px
  there), and pixels paler than the area become a paler, brighter blue. Ways round it: paint
  a little inside the cloth, or a smaller soft edge. Not tried: a soft edge that goes
  inwards only, or pixels much paler than the area left alone.

## Low Priority

- ONNX Runtime writes its own messages to the console, not to the run's log: a
  `generate` on the card prints about 1,135 `[W:onnxruntime ...]` lines on stderr
  (QA pass 40, Windows CUDA, about 590 KB: initializers that appear in the graph's
  inputs, Memcpy nodes, nodes not given to the preferred provider), and none is in
  the log file. The first kind is gone from a model imported after 2026-12-14: the
  export kept every weight as a graph input (`export_trace.py`); an older import
  keeps those warnings until it is imported again. The environments are made at the WARNING level with the runtime's
  default logger (`SdTypes.hpp`, `SmallModel.cpp`). To do: a logging function of
  ours given to each `Ort::Env`, which writes the runtime's messages to the run's log
  (the nodes on the processor say something about speed) and prints only its errors
  on the console.
- The Python side of a training has no test: the training loop (`train_lora`) is
  checked only by a real training. Tested beside it (`tests/scripts/`): the rules that
  need no model (`test_lora_train_rules.py`: the pairs, the trigger word, the sizes,
  the layer names, the steps and the files), and on a stand-in UNet where the LoRA
  layers go, that they start as nothing and learn, and the file written
  (`test_train_lora.py`). Not looked at: what a few steps of the real loop on that
  stand-in could check in seconds.
- Tools proposed and not adopted (one developer, no CI; each is run by hand):
  - clang-tidy, more checks in `.clang-tidy` (today `bugprone-*`, `performance-*`,
    `modernize-use-override`, `misc-unused-*`): `misc-include-cleaner` (dead includes,
    compile time), `readability-function-size` with a limit such as 150 lines (new god
    functions), `modernize-use-nodiscard` (ignored results),
    `cppcoreguidelines-pro-type-member-init`, `concurrency-*`. Cost: a first pass to
    make the code pass, then nothing.
  - The app itself under ASan + UBSan on the Linux CPU build, one generation (memory
    errors in the pipeline and the loader; the `asan` preset builds `domain_tests`
    only). ASan with ONNX Runtime works but is slow: once, by hand.
  - A pre-commit hook: the format check (`clang-format --dry-run` on the diff) and
    `ctest` of `domain`, seconds per commit; lint stays by hand.
  - Coverage (`--coverage` on `domain_tests`, `gcovr`): which rules have no test, in a
    build folder of its own, once per step of the port.
  - Not worth it: include-what-you-use (noisy; clang-tidy's include-cleaner does most
    of it).
- A long prompt in the Qt window's prompt field: not tried. The window of before lagged
  with one (QA pass 35b, O3; confirmed by Guillaume, Windows, build `e0b9390`): the
  prompt of `img_1797025172591258600.png` in the output folder, 2000 characters as
  compiled, 279 words, 127 items between commas, on an SDXL model. Its cause was not
  looked for and its text field is gone. To do: that prompt typed and edited in
  Create, in Simple and in Blocks; the item goes if nothing lags.
- The memory meter reads about 0.27 GB above `nvidia-smi` (QA passes 38 and 39, the Qt
  window's top bar; the same figure is in the logs and the out-of-memory messages).
  Read in the code, not verified by a run: `GpuMemoryMonitor.cpp` asks
  `nvmlDeviceGetMemoryInfo`, whose "used" counts the memory the driver keeps for
  itself; `nvidia-smi` asks `nvmlDeviceGetMemoryInfo_v2`, which gives that part aside
  as "reserved". To do (decided 2026-12-13): ask the `_v2` call and show "used"
  without the reserved part, "free" as the driver gives it (the reserved part is not
  the app's to take), the first call kept for a driver that lacks `_v2`.
- The Qt window's text has ClearType's coloured edges on Windows (QA passes 37 to 39,
  seen in enlarged screenshots; left as built, 2026-12-13: the app sets nothing and Qt
  follows the system). Not settled by a look: whether grey smoothing reads better on
  the window's dark surfaces. To do, some day or never:
  one build with grey smoothing forced (which Qt setting gives the best letters is to
  try), the same screens beside today's on Windows, judged by Guillaume's eye at
  normal distance, at the small sizes (10 to 13 px) above all.
