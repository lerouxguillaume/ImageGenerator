# Roadmap: generation in PyTorch (the engine)

The plan for moving the generation from ONNX Runtime in C++ to PyTorch in a Python
process of its own, the engine. It follows the rules of
`roadmap.md` (only what is not built; a step that is built is cut to what is left in the
same commit, and the decisions that hold go beside the code or in `docs/`). Unlike
its sections, the steps have an order: each needs the ones before it.

Branch `engine`, made from `qt` on 2026-12-14 and put on `main` on 2026-12-18, once
the Qt window was merged there: the window is built, and the engine comes under it.

**The branch between two steps** (Guillaume, 2026-12-18: the import switches to the
engine's format at once, not both formats until the ONNX path goes). Since step 1 the
app imports and lists models of the engine's format only. Since step 2's point C the
engine makes an image from a prompt on them, and anything else asked of one is refused
by its name ("... not built yet"). A feature is back when its step is built. The ONNX path is still whole behind `--model-dir` (the
commands, the golden harness, the runtime tests), with the ONNX imports of
`~/sd_models/`: the side-by-side checks run the old path that way.

The engine is not a script: it is a second program of the app, which every image goes
through. It is built to the same standard as the C++ side: a package of its own, a
written protocol, tests on every step, lint and type checks in `ctest`.

## Why

Decided by Guillaume on 2026-12-14, after the rework of the export (`export-dynamo`,
steps 1 to 4 of its plan) kept meeting the limits of the exporter and of ONNX Runtime:
a wrong image from ONNX Runtime's Flash attention at head size 160, no kernel for
GroupNormalization (the SDXL VAE slow, latent hires at 1.5x out of memory on 12 GB),
SDXL sessions loading in 17 to 95 s, weight names lost or folded (LoRAs), a Concat of
fp16 and fp32 the exporter writes without promotion. C++ was never what made the
generation fast: almost all of a step is GPU work, the same kernels whoever calls them.

Measured on the Linux box on 2026-12-14 (RTX 4070 SUPER, torch 2.15.0+cu132, diffusers
0.43.0, fp16, SDPA attention, DPM++ 2M Karras, seed 42; the app's figures from the
same day's logs, old export):

- SD 1.5, 512, 20 steps: 44 ms a step against 87; VAE decode 65 ms (fp16) or 124 ms
  (fp32) against 170.
- SDXL (dreamshaperXL Lightning), 1024, 6 steps, guidance 2: 238 ms a step against 377;
  VAE decode in fp16 285 ms against 1.5 s, no NaN, 0.06/255 from fp32.
- SDXL latent hires decode at 1536 in fp16: 1.25 s, peak 10 GB: it fits.
- Load: SD 1.5 2.1 s (app 2.8); SDXL from the single safetensors 51 s + 9 s to the card
  (app 6 s), which a conversion at import should remove (step 1 times it).
- First image after a load 9 to 11 s with cuDNN's autotune on.
- `torch.compile`: SD 1.5 at 40 ms a step, for a 200 s first run and 11 GB of RAM:
  not taken.

The time from a cold start, worked out from these (four parts estimated, each measured at
the step that reaches it): one image is 2 to 6 s slower than today; from about the third (SD 1.5) or the
fourth (SDXL, converted) image on, the engine is ahead, and once a model is loaded each
image takes about half the time. In the window the engine starts with it, so the cold
start is mostly hidden; the command line pays it at each command, the golden harness
and the QA commands included: accepted.

**What it costs, said once:** today an image is made without Python. With the engine
the Python environment is on the path of every image: no environment, no image. Its
install (torch for CUDA, several GB), its state and its versions become part of the
app's own health, checked at each start of the engine (see "The environment").

## The shape

- **One engine process per app process**, started by the app, one model loaded at a
  time. Started with the window so that its start (torch's import, the model's load)
  overlaps the typing of the prompt; started by a command at its first run.
- **C++ keeps what decides; the engine keeps the denoising loop.** C++: the job
  builder, the prompt DSL and its compile to chunks and weights, the LoRA picks, the
  noise, the plans (size, hires, detail, regions, outpaint, the upscaler's tile grid),
  the ControlNet card and its control image, the edit session, the gallery, the
  settings, the commands. The engine: the models, the sampler and everything done at
  each step (the guidance and its rescale, the negative guidance, the regions' extra
  UNet calls, the inpaint mask put back at each step, the ControlNet's strength and
  step range), the hires second pass, the VAE, the upscalers. It takes a job with
  everything resolved and gives back images; it reads no setting and decides no plan.
- **The seam is `sd::Pipeline` and the three users that reach past `run()`**: the
  Detailer (`runPipelineOnImage`), the Upscale action (`upscaleFile`), the LLM's
  release before it loads (`EnhancerSession`). A new client behind the same interface
  serves them all, so `GenerationService`, the window and the commands do not change.
  What the interface has for ONNX Runtime only goes with it: `profileSessions`,
  `inferenceFailureSeen` / `markInferenceFailureSeen` and the exit after a GPU error
  (`releaseModelBeforeExit`, `e50f237`): a torch out-of-memory error is an exception
  the engine catches, and the engine is restarted if it is left unusable.
- **The noise stays in C++** (`SdNoise`, `std::mt19937_64` with its own Box-Muller): a
  seed gives the same noise as today. C++ draws every stream of a run in the order the
  run takes it and sends them with the job: the starting latent of each image, the
  noise of every step for the samplers that take one (Euler a, LCM), the hires pass's,
  the img2img offsets. The engine draws no random number (SDXL at 1024, 20 steps of
  Euler a: 21 x 65 536 floats, 5.5 MB a image). **Our sampler is ported to Python**
  (DPM++ 2M, Euler, Euler a, LCM; Karras, Normal, SGM uniform), not replaced by
  diffusers' schedulers, and checked against the C++ one before that one goes. An
  image of an old record is close but not pixel-identical (other fp16 kernels).
- **diffusers for its models only**: `UNet2DConditionModel`, `AutoencoderKL`,
  `ControlNetModel`, the CLIP text models of transformers; never a `DiffusionPipeline`,
  never a diffusers scheduler. The loop is ours.
- **The memory of the card has one owner at a time.** The engine owns it while a model
  is loaded. The detectors run on the CPU (below), so a ControlNet preview or a Detail
  never takes the model off the card. Before anything else in the app uses the card
  (an LLM on CUDA, the training), the app sends `release`: the engine drops the model, empties torch's
  cache (`torch.cuda.empty_cache()`) and says what it still holds (its CUDA context,
  a few hundred MB, measured at step 6). Where that is not enough (the training), the
  engine is stopped, which gives back its context too. The upscalers run in the engine
  (below), so a hires pass with an upscaler never leaves it.
- **The upscalers move into the engine** (Guillaume, 2026-12-14): Real-ESRGAN models
  are PyTorch models, loaded with `spandrel`. A hires pass with an upscaler (decode,
  upscale, encode, second pass) runs whole in the engine; the Upscale action is an
  engine job. The tile grid and the blend weights stay the C++ plan
  (`upscale::UpscalePlan`), sent with the job. The upscaler files become safetensors
  (`scripts/fetch_upscalers.sh` and the files' `upscalers/<id>.json` change with
  them); the catalog (`catalogs::Watcher`) lists them by their new extension.
- **Stays on ONNX Runtime in C++**: the detectors (pose, depth, the Detailer's face
  detector) and the LLM (onnxruntime-genai). Small models, not part of this change.
  **The detectors move to the CPU** (Guillaume, 2026-12-14), if step 6 finds them fast
  enough there: on CUDA today (`SmallModel`), with ONNX Runtime's arena, which keeps
  what it took, each ControlNet preview or Detail would make the engine drop its model
  (an SDXL reload of seconds before the next image). On the CPU the engine is the
  card's only user and the C++ build needs ONNX Runtime's CPU package only (the LLM's
  onnxruntime-genai keeps its own CUDA build while a model folder names CUDA). If
  they are too slow on the CPU, they move into the engine instead.
- **No vendor lock-in**, so that AMD or Intel can be added later: the device is a
  setting sent at the engine's start, never a hard-coded `.cuda()`; attention through
  torch's SDPA, no xformers, flash-attn or CUDA kernel of our own; the Python
  environment's plan picks the torch build (CUDA now; ROCm or XPU later); the card's
  memory is read through the engine, not through NVML. NVIDIA only for now
  (Guillaume, 2026-12-14); DirectML was not supported before either.
- **Loads no pickle.** The engine opens safetensors and the converted diffusers folder
  only; a `.ckpt` or `.pt` checkpoint is read once, at import, by the import's
  conversion (`weights_only=True`), never by the engine. The same for the upscalers
  and the LoRAs.
- **No backward compatibility** (Guillaume, 2026-12-14): an ONNX import is refused with
  a message to import the model again.

## The protocol

Written down in one place (`engine/protocol.md` beside the code, and the message
types in one Python module and one C++ header), tested from both sides. That file is
the reference for what is built (the messages, their fields, the failures); what
follows is the plan it was written from, and what is still to come.

- **The channel**: JSON lines, the app to the engine on its stdin, the engine to the
  app on a pipe of its own (a descriptor given at start), not its stdout. Its stdout
  and stderr are both the log: the engine points `sys.stdout` at stderr before any
  import, so a `print`, a tqdm bar or a library's warning can never break a message.
  The app writes the engine's stderr into the run's log file (`src/log`), each line
  marked as the engine's.
- **The handshake**: the engine's first message is `ready`, with the protocol's
  version, torch's, diffusers', CUDA's and the device's name and memory; the app
  refuses an engine whose protocol version is not its own and says why. The versions
  go to the log.
- **A job**: an id, the job resolved (everything `GenerationParams` holds, the prompt
  compiled to chunks of token ids and weights), the paths of its large data in a
  temporary folder of the run (the noise streams, the init image, the mask, the
  control image), the output paths. Out: `stage`, `step` (with the latent of the step
  for the preview: C++ keeps `preview::toFrame`), `image` (a file written), `done`,
  `failed`. Every message out carries the job's id.
- **Failures** have a kind the app maps to its own messages (`failure::Notes`,
  `failure::Error`): out of GPU memory, a model that cannot be loaded, a bad input,
  an internal error (with its Python traceback in the log, not in the message).
- **Cancel**: a message with the job's id, read by a thread of the engine while the
  GPU works, checked between steps, between tiles, and between the parts of a load.
  A cancel that is not answered within a time set at step 2 (the VAE decode of a
  large image, a load stuck in a read) ends in the engine being killed and started
  again; the run says it was stopped.
- **The lifecycle**: states starting, ready, busy, stopped, which the client works out
  from the messages and the window shows. The engine exits when its stdin closes, so a crash of the app leaves
  no engine behind (the Job Object on Windows, the process group on Linux, as
  `Subprocess` does now). A crash of the engine is seen, logged, said to the user, and
  the engine is started again; after three crashes in a row it is not, and the window
  says so. While busy the engine sends a beat about every second from a thread
  of its own, whatever the GPU is doing (a long decode, a load, an upscale
  send nothing else for a minute): no beat for a set time is a hang, treated as a
  crash.

## The environment

- The engine runs in the Python environment the app already installs for the import
  and the training (`src/import/PythonEnvPlan`); on Windows it already holds torch
  2.15.0+cu132. Its packages are pinned by the constraints file, the engine's added.
- At its start the engine checks its packages' versions against the pins and refuses
  to start on a mismatch, with a message the window shows (the environment to repair),
  instead of making images with an untested set.
- The engine's code is a package of the repo, `engine/`, not a file of `scripts/`;
  it is deployed with the app and started as `python -m engine`.
- What the user sees when there is no environment yet (the first start): decided at
  step 2, the window's frame showing the engine's state.

## Where the code goes

Every file of `src/sd/ort`, `src/sd/core` and `src/sampling`, and what becomes of it.
"Python" means its logic is ported to the engine and the C++ file goes at step 8.

| File | Becomes |
| --- | --- |
| `sd/ort/SdPipeline`, `SdRun`, `SdPipelineImage` | the client of the engine, same interface |
| `sd/ort/SdDenoise`, `SdUNet`, `SdHires`, `SdControlNet`, `SdVae` | Python |
| `sd/ort/SdTextEncoder` | Python (the encode); the chunks and weights come compiled from C++ |
| `sd/ort/SdRunSources`, `SdRunOutput` | split: reading the sources and writing the PNG with its record stay C++, the latents' use goes to Python |
| `sd/ort/Upscaler` | Python (the model run); `upscaleFile`'s file handling and record stay C++ |
| `sd/ort/Detailer` | C++ (the detection, the crops, the paste back); each crop an engine job |
| `sd/ort/ControlImage`, `PoseDetector`, `DepthDetector`, `SmallModel` | C++, on ONNX Runtime, on the CPU (step 6) |
| `sd/ort/ModelManager`, `SdLoader`, `LoraInjector`, `LoadStopped`, `InputDtypes`, `OrtFeed`, `OrtFailureError`, `SdUtils`, `SdTypes`, `SdTiming` | go (their part for the detectors kept where `SmallModel` needs it) |
| `sd/core/SdNoise`, `GenerationParams`, `RecordParams`, `DetailRequest`, `LoraEntry`, `TextReuse`, `SdModelConfig` | C++ |
| `sd/core/LoraParser`, `LoraMath`, `SdLoraMatch`, `SdSafetensors` | go: a LoRA is read and applied by diffusers with PEFT (Guillaume, 2026-12-19; step 5 has the measure and the story) |
| `sd/core/OnnxControlInputs`, `OnnxTextLength`, `OnnxIndex`, `OnnxParser`, `ProtoWire`, `SdOnnxPatcher`, `ExecutionPlan`, `OrtFailure`, `ParallelFor` | go |
| `sampling/SdSampler`, `SdScheduler` | Python, checked against the C++ one first; the names and ids (`samplerLabel`, `scheduleFromId`) stay C++ |

## Tests

From step 2 on, not at the end:

- **Python**: pytest for the engine in `tests/engine/`; ruff and a type checker
  (pyright) on `engine/`; all three in `ctest` beside `domain_tests`.
- **The toy model**: a diffusers UNet, VAE and CLIP of a tiny config with seeded
  random weights, made by the test (a few kB, as the toy ONNX model of
  `tests/runtime/`); the engine runs a whole job on it on the CPU in seconds.
- **Parity, before any C++ goes**: the Python sampler against the C++ one on fixed
  inputs (fp32, CPU, every sampler and schedule; a relative tolerance about 1e-5, the
  figure set from the first comparison: C++ and torch round `exp`, `log` and `sqrt`
  differently); the noise streams read back
  equal to `NoiseRng`'s; the prompt's weights applied the same way; the inpaint blend
  and the regions' mix on fixed latents.
- **The client**: the C++ client against a fake engine (`tests/engine/fake_engine.py`,
  a small Python script that answers as told): built, the `engine` area of
  `domain_tests`. It also gives every line the app writes to the engine's own reader.
- **Side by side**: for each feature of steps 3 to 6, the old path and the engine on
  the same model, seed and job, the mean difference under a figure set at step 2
  (today's export change measured 0.08 to 2.6/255); the ONNX path is deleted only once
  all of them pass and the Windows QA is done.

## The order of work

Each step ends with its build, its tests (the ones above it has reached) and a look at
the images, under the guard on the Linux box. There is no step of measures before the
work (removed on 2026-12-18, Guillaume: no figure could reverse the decision): what
was still estimated is measured at the step it decides, on the engine's own code.

1. **Import**: built on 2026-12-18 (`scripts/convert_checkpoint.py`; what it checks
   and the layout of `model.json` are in `docs/import.md`). Left: nothing but what the
   later steps name. The ControlNet import is still the ONNX export (step 6), so the
   export scripts and the ONNX packages stay until step 8; a pickle (`.ckpt`) is not
   read (the window takes `.safetensors` only).
2. **The engine's skeleton**, in four points (Guillaume, 2026-12-18).
   **A, built on 2026-12-18**: the `engine/` package (`python -m engine`), its protocol
   (`engine/protocol.md`, version 1), the check of the packages against the pins, load
   and release, txt2img on both families with DPM++ 2M Karras, cancel, the beat; the
   conversion moved into it (`engine/convert/`); pytest on toy models, ruff and pyright
   in `ctest`. Run on the processor on toy models only: no real model, no card yet.
   **B, built on 2026-12-18**: `Subprocess::startTalking` (a writable input, a pipe of
   the child's own for its messages, on Linux and Windows), the message types of the
   app's side (`src/engine/EngineMessages`), the client (`src/engine/EngineClient`: the
   handshake, one request at a time, a cancel through the run's stop token, and what
   follows a crash, a hang, a cancel not answered, three crashes in a row), tested
   against a fake engine (`domain.engine`). Its Windows half is compiled and has never
   run: step 3.
   **C, built on 2026-12-18**: `sd::Pipeline` routes a model of the engine's format to
   the engine (`src/sd/engine/EngineRun`, `src/engine/EngineJob`) and an ONNX folder
   given with `--model-dir` to the old path; `main()` gives it the command line (the
   environment's Python, `--pins` with the two files of `scripts/`, `cuda` when the
   build uses the card). Real images of SD 1.5 and SDXL on the card from `generate`.
   What the engine does not make is refused by name before it is asked (a LoRA, an
   Edit, a mask, an extension, hires, a ControlNet, regions, the faces fixed or an
   image sharpened; until step 4, another sampler or schedule and a prompt with
   weights).
   Settled by what was measured that day (the card was in use by other programs, so
   no time is kept as a figure):
   - cuDNN's autotune stays off: about 5% per step, against 4 s at each new size and
     another image for the same seed.
   - SD 1.5's text encoder stays fp32 (fp16: up to 123 of 255 on a pixel); its VAE in
     fp16 is the fp32 image to 1 of 255, with 500 MB less of the card.
   - SDXL's text encoders wait in the computer's memory and are on the card only
     while they encode (`model.text_rests_off_device`): left there, a 1024 x 1024
     run filled a 12 GB card (3.5 s a step, a decode of 43 s).
   - At rest the engine takes 822 MB of RAM and 180 MB of the card; after a release
     it keeps about 240 MB of the card and does not give its RAM back.
   Measured on 2026-12-18 with the card free (about 200 MB held and 6 to 40% busy by
   another program before each run), from `generate`, the second image of two, the
   same prompt, seed and settings both ways:
   - SD 1.5, 512 x 512, 20 steps, guidance 7: 49 ms a step and a decode of 70 ms
     through the engine, 87 ms and 145 ms through ONNX; the engine took 2.9 GB of the
     card (3.1 GB read from outside), ONNX 4.6 GB. The whole command: 17 s against
     10 s (the engine ready in 5 s, the model loaded in 6.7 s against 4 s).
   - SDXL, 1024 x 1024, 8 steps, guidance 2: 252 ms a step and a decode of 0.3 s
     through the engine, 388 ms and 0.4 s through ONNX; the engine's tensors took
     8.4 GB and the card read 10.4 GB from outside (ONNX: 11.3 GB). The whole
     command, the files in the disk cache: 17 s against 15 s.
   - The first image of an engine run is slower than the next ones (93 ms a step for
     49 on SD 1.5, 340 to 386 for 252 on SDXL).
   - The crossing of SDXL's text encoders costs 2.5 to 3.1 s at each run once their
     files are in the disk cache (ONNX encodes in 0.1 s); the first run after the
     files left the cache took 13.8 s for it and 18.5 s for the load, 42 s in all.
   - SDXL at 1216 x 1216, the largest a first pass is given (1536 asked for is run at
     1216; larger is hires, which the engine does not make yet): 391 ms a step, a
     decode of 0.5 s, 8.6 GB of tensors, and the card read full from outside
     (11.9 GB, "0 MB free" in the engine's line) with no slowdown: what torch keeps
     for itself, not what the run needs.
   - `engine::Times` keep their starting values: ready came in 3 to 5 s, and nothing
     measured here asks for another.
   Left of C:
   - the encoded text kept between two runs of one engine: built in point D;
   - the card's memory at a size above 1216, with hires (step 4); SDXL's VAE and text
     encoders in fp16;
   - SD 1.5 at 512 x 768, seed 42: the engine's image and the ONNX path's are the
     same composition and differ in details (mean 7 of 255): step 4's parity tests;
   - no image forms in the window during a run (the engine sends no latent yet);
   - `engine/` and `scripts/` are copied beside the binary when it is linked: after
     a change of a Python file alone, `cmake --build` copies nothing.
   D, the window, in three parts. **The first is built** (2026-12-18): the window
   starts the engine once it is shown, when the list has a model and the
   environment's Python is there (`window::EngineWatch`, `Pipeline::startEngine`); it
   is a line of Activity while it starts and one notice with "Try again"
   (`engine.retry`) when it is not started again (`engine::statusOf`); a Cancel
   during its start ends the start; what installs or changes the Python packages
   (an import, the Settings row) stops it meanwhile and starts it after, and a run
   asked meanwhile is refused with the reason (`Pipeline::withEngineStopped`). Seen
   in the window on the card (Linux, Xephyr): SD 1.5 with Generate pressed while the
   engine started, its image the `generate` command's pixel for pixel, a second
   Generate in 1.6 s; SDXL; a Cancel during the steps answered in 35 ms and the next
   image by the same engine; the engine killed during a run, said in a notice, and
   a new one started by the next run.
   Left of D:
   - not seen in the window: the "Try again" notice (only the tests make an engine
     that cannot be used), the engine stopped around a real change of packages;
   - a window closed while the packages change starts an engine for nothing before
     it ends (a few seconds);
   - the training leaves the engine alive with its model released, until step 7;
   Removed (Guillaume, 2026-12-18: the check of an import by a run is not made; the
   conversion checks every weight, the engine refuses an output that is not a number
   at each run and names the part): the importer's `Verifying` state and its checks,
   the `VERIFY:` line of a script, the rows of checks of the Import view and of the
   `import` command. `scripts/verify_model.py` stays until step 8, called by nothing.
   One state of the Python packages (Guillaume, 2026-12-18): which packages is the
   computer's, the CUDA ones on Windows with an NVIDIA card and the plain install
   anywhere else (`pyenv::stateOf`); the switch of Settings, its confirmations, "Back
   to light", `settings.pythonother` and the `.state` file are gone, and nothing goes
   back to light (`pyenv::wantedFor`). The Settings row is a status line with one
   button, only when the packages are missing or not the app's; `python-env` takes no
   state. Never run on Windows, where it matters: step 3.
   The encoded text kept between two runs (Guillaume, 2026-12-18): a loaded model
   keeps the 16 texts it encoded last, known by their chunks as the app sent them
   (`text.encode_all`, `Model.texts`), and SDXL's encoders cross to the card only when
   a text of the run is missing: the same prompt again crosses nothing, another prompt
   with the same negative encodes one text. They go with the model. In the window the
   crossing took 0.8 to 2 s at each Generate of a warm engine. Measured on 2026-12-18
   in the window (the SDXL Lightning model, 1024 x 1024, 25 steps; the card 16 to 24%
   busy with other programs, so the times are indicative): the text is ready in 0 ms
   when both texts are kept, in 2.5 s when one is encoded, in 4 s for the first run
   of an engine; a Generate with the same texts is 6.8 s in all, 6.5 s of them the
   steps. `generate`, one engine per command, gains nothing. For
   step 4: a LoRA that changes the text encoders changes the encoding, so the LoRAs
   belong in the key then (the comment of `encode_all`).
   Later than this step: `scripts/train_lora.py` moves into the package at step 7; the
   ONNX export scripts stay in `scripts/` until they go at step 8. Until then they take
   what they share with the conversion from `engine/convert/loading.py`.
3. **Windows, a first run**, made after step 4 and before step 5 (Guillaume,
   2026-12-18: the card was busy; what it risks is the app's side, the process and
   the pipes, which step 4 does not build on; the numbers of the steps are kept, the
   commits name them): the cross-build, the engine started from the app on the
   box, one image of SD 1.5 and SDXL, a cancel, a crash: process, pipes, paths with
   accents, the antivirus, the start time on Windows and step 2's figures there,
   before more is built on them.
   **Run on 2026-12-18 from the command line** (`b636ca6` deployed to
   `image-generation`, the commands started through WMI; no code changed for it).
   The Python packages were already the app's (`python-env`: nothing to install);
   the two imports made their folders (SD 1.5 in 31 s, SDXL in 55 s). Through the
   engine: an SD 1.5 image (ready in 6 s, the model loaded in 2.5 s, 12 s in all) and
   an SDXL one (the model in 7.7 s, the text in 1.8 s, 17 s in all), the Linux
   engine's images to the eye (mean 0.3 and 0.6 of 255, not the same bytes); a cancel
   during the steps answered in 53 ms and the next image by the same engine, the
   same bytes as the first; an image written to `sortie été\image é.png`; the engine
   killed during a run said by the app ("The image engine stopped unexpectedly. It
   is started again at the next run.", exit 1) with nothing left on the card; the
   app killed during a run: the engine gone within 2 s. The engine is two
   `python.exe` there, the environment's launcher and the interpreter, and the
   second goes with the first. A step took 69 to 93 ms on SD 1.5 and 321 ms on SDXL,
   the card 16 to 27% busy with other programs: indicative, as the engine's start
   (4 to 6 s against 2.5 s on Linux). Nothing was refused by the antivirus.
   Left: the window on Windows (`qa.md`); a real install or update of the packages
   there; the app killed while its engine is idle (`backlog.md`).
4. **The prompt and the samplers**: the C++ compiler's chunks and weights applied to
   the embeddings; SDXL's two text encoders and the pooled text; the CLIP padding
   rules of `CLAUDE.md` kept; every sampler and schedule, with the noise streams; the
   parity tests of the sampler and the prompt.
   **The weights, built on 2026-12-18**: a weight multiplies its encoded token, after
   the encoder and in fp32, with nothing else corrected, as `SdTextEncoder.cpp` does;
   for SDXL the same weight on both encoders' halves, the pooled text not weighted
   (`engine/text.py`, `_weighted`). The refusal of a weighted prompt is gone on both
   sides.
   Clip skip is not in this step (Guillaume, 2026-12-18): the app has none, both
   paths read the layer before the last one; as a setting it is a new feature
   (`ideas.md`, "Other features mentioned").
   **The schedules and Euler, built on 2026-12-18**: Normal and SGM uniform and the
   Euler step, ported as Karras and DPM++ 2M were (`engine/sampling.py`); the app
   refuses only Euler a and LCM (`engine::whyNotYet`). The parity of the two sides
   is one file of fixed cases, `tests/engine/sampling_parity.json` (the three
   schedules at 1, 4, 20 and 30 steps with the timestep of each level; five steps
   of each sampler down two schedules), written from the C++ (`domain_tests models
   sampling --debug-write-parity`) and checked by `domain.sampling` and by
   `test_sampling.py`. The timesteps are equal; the levels and the latents agree
   to one part in a hundred thousand, the measure of the tests: 6 parts in ten
   million on a Karras level (numpy's `pow` against glibc's), 1.4 in a million on
   a latent after three steps of DPM++ 2M, the roundings of the steps added up. So
   the port is not "to the last bit".
   **Euler a and LCM, built on 2026-12-18**: the two steps ported, each given the
   noise it adds. The app draws it: the noise file of an image holds the starting
   noise, then one latent for each step but the last, from the one stream of the
   seed in the order the ONNX loop draws them (`engine::noiseOf`,
   `engine::noiseLatents`; `sampling.noise_blocks` on the engine's side, which
   refuses a file of another size). SDXL at 1024 x 1024 and 30 steps: 8 MB in the
   run's folder. The app refuses no sampler any more. The parity file has the two
   samplers, with fixed noise in their cases. Every sampler and schedule of the app
   is in the engine.
   **Checked on the card on 2026-12-18** (`build-cuda` at `b9c4256`, the card free;
   `generate --no-config --no-boosters`, seed 42, the engine's image against the ONNX
   path's; SD 1.5 hassaku at 512 x 768, 20 steps, guidance 7; SDXL DreamShaper
   Lightning at 1024 x 1024, 6 steps, guidance 2). The mean difference of 255, and
   for scale DPM++ 2M against Euler on one path: 10 on SD 1.5, 24 on SDXL.
   - DPM++ 2M and Euler with Karras, Normal and SGM uniform: 0.4 to 1.1 on SD 1.5,
     1.8 to 3.3 on SDXL, the same image to the eye; DPM++ 2M with Normal on SDXL is
     at 7.3 (six steps of Normal on a Lightning model are harsh on both paths, the
     composition is the same).
   - A weighted prompt (`(...:1.3)`): 1.1 on SD 1.5, 2.9 on SDXL; the weight moves
     the image as much on both paths (40 and 11.5).
   - Euler a: 1.8 on SDXL; on SD 1.5 3.7 at 512 x 512 and 20 steps, 2.3 at 512 x 768
     and 6 steps, so the 19 latents of step noise are read in their order, on a size
     that is not square too. At 512 x 768 and 20 steps the engine made no image of
     seed 42: its VAE in fp16 gave values that are not numbers (`backlog.md`); seed
     43 made its image.
   - LCM, on models not made for it: 2.2 on SDXL, 3.5 on SD 1.5 at 6 steps; at 20
     steps on SD 1.5 the two paths give two images of the same subject (22 and 26),
     whatever the size: it reads the noise Euler a agrees on, so what is left is a
     plain model at guidance 7 carrying small differences from step to step.
   Left: LCM on a model made for it, which needs the LCM LoRA (step 5); the VAE's
   precision (`backlog.md`).
5. **LoRAs** (several, each with its strength, fused; a change of strength unfuses
   from a kept copy or loads again, never fuses on top), **img2img**, **hires** (latent,
   pixel, upscaler), the **upscalers** (the Upscale action too), the **latent preview**.
   Measured first: a LoRA's load and fuse on SD 1.5 and SDXL, and which of our LoRAs
   PEFT reads (each LoRA on the box), which says whether our parser stays.
   **Measured on 2026-12-19** (the card free, 267 MiB; diffusers 0.43.0 with PEFT
   0.22.0 put in a scratch folder, the app's packages have none; the 27 files of
   the share's `lora` folder, 15 of SD 1.5 and 12 of SDXL, ranks 8 to 256, each
   loaded, fused, unfused and put back on hassaku and DreamShaper XL Lightning
   loaded as the engine loads them; strength 1, one LoRA at a time, no image made).
   - What is read: 26 of 27 whole, every layer of the file on the UNet and the text
     encoders, with no warning, the LCM and Lightning LoRAs and the app's trainings
     among them. `Warrior_Couture.safetensors` (SD 1.5, LyCORIS, `lora_mid` layers)
     is refused by diffusers' conversion (`ValueError`); `LoraParser.cpp` has a
     branch for those layers. No file of the box is DoRA, LoHa or LoKr; diffusers
     drops DoRA's keys with a warning only.
   - SD 1.5: the file read in 0.06 to 0.8 s, loaded into the UNet in 0.19 to 0.85 s
     and the text encoder in 0.09 to 0.57 s; the fuse 22 to 40 ms (0.5 s for LCM's
     278 layers), the unfuse 15 to 66 ms; 192 to 555 MiB more on the card.
   - SDXL: the file read from the share in 0.65 to 2.0 s; into the UNet in 0.86 to
     1.4 s at rank 16 to 32, 2.4 s at 64, 5.2 s at 128; into the text encoders in
     0.55 to 0.69 s; the fuse 82 to 315 ms (0.62 and 0.75 s for the two largest),
     0.25 to 0.3 s for the text encoders, which are in the computer's memory; the
     unfuse 54 to 133 ms; 257 to 838 MiB more on the card. A LoRA of rank 32 with
     text layers is 3.5 to 4 s from its file to fused, the load the long part.
   - An unfuse does not give the model back: every fused tensor of the UNet differs
     from the original, by up to 0.0005 on SD 1.5 and 0.0002 on SDXL (fp16). The
     kept copy put back is the same bytes, in 137 to 177 ms on SD 1.5 and 0.40 to
     0.48 s on SDXL. It costs the computer's memory: 5 GB for SDXL's UNet (the
     measure's process, which also kept the two text encoders, peaked at 12.8 GB
     with 3.4 GiB left available; 3.8 GB on SD 1.5).
   **Decided (Guillaume, 2026-12-19): the library.** A LoRA is read and applied by
   diffusers with PEFT, the tools as they are, and not by code of ours: one file of
   the 27 is then refused, which is accepted. The decision came after a first build
   the other way: "our parser stays" was first written here, on an "agreed" that
   was read as that choice, and the LoRAs were built and committed with our own
   reading and fuse (`c0dc5a8`, the two paragraphs below "Cut in points"); its
   reasons did not hold up (as built it is slower than the library, 10.4 s against
   2 to 3 on SDXL). What changes: PEFT in the app's packages; `engine/lora.py`'s
   reading and maths and `tests/engine/lora_parity.json` replaced by the library's
   calls; the job's `loras`, the stage, the app's side and the tests of what a run
   does stay. To measure first, on the card: a step with the LoRA left beside the
   model (not fused: taking it off or changing its strength is then exact and at
   once, each step costs more) against fused (the library's unfuse is not exact,
   above, so the originals are then read back from the model's file). To refuse
   ourselves: a DoRA file, of which diffusers drops a part with a line in its log.
   **Cut in points (Guillaume, 2026-12-19)**: the LoRAs; LCM on a model made for it
   (step 4's last check, with the LCM LoRA); img2img; hires, latent then pixel; the
   upscalers; the latent preview.
   **The LoRAs, built on 2026-12-19 with our own code** (`engine/lora.py`, `c0dc5a8`;
   to be replaced by the library, above): a file's layers read and
   named as `LoraParser.cpp` does, the change of a weight as `LoraMath.cpp` and the
   injector's alpha rule give it, matched to the model's own layer names (no search
   by suffix: `SdLoraMatch` has nothing to port). A fused weight is its original
   plus the changes of all the run's LoRAs, summed in fp32 and narrowed once; the
   model keeps the original of each changed weight in the computer's memory (only
   those: Guillaume, 2026-12-19) and what is fused, so the same LoRAs again cost
   nothing and any other list starts from the originals. A stop or a failure during
   a fuse gives the model back plain. A fused weight that is not numbers refuses the
   run and names the LoRA (Guillaume, 2026-12-19; the ONNX path passes that weight
   over and saves the image). The kept texts go when a text encoder's weights
   change. The job has `loras` (protocol 2) and a stage, `applying_loras`, shown as
   the model's load. The two sides are held to `tests/engine/lora_parity.json`,
   written from the C++ (`domain_tests models lora --debug-write-parity`).
   **Checked on the card on 2026-12-19** (`build-cuda` at `c0dc5a8`, the card at 279
   to 314 MiB before each run; `generate --no-config --no-boosters`, seed 42, DPM++
   2M, Karras; hassaku at 512 x 768, 20 steps, guidance 7; DreamShaper XL Lightning
   at 1024 x 1024, 6 steps, guidance 2). The engine's image against the ONNX
   path's, the mean difference of 255, without the LoRA and with it, and what the
   LoRA itself moves on each path:
   - SD 1.5, goblin at 1: 0.5 and 7.1 (49 and 48); at 0.5: 8.2 (33 and 32 from
     strength 1); `Warrior_Couture`: 18.4 (72 and 72). SDXL, JesscaTG: 2.9 and 11.2
     (47 and 47). The same picture to the eye, small things apart (an arm, a cloth;
     the figure's pose for `Warrior_Couture`).
   - With a LoRA the two paths agree less closely than without. What says the LoRA
     is applied the same: goblin's fused weights are the ones diffusers with PEFT
     gives, the same 192 and 66 changed, no difference at all (the processor, fp32);
     with its text layers fused the two paths' encoded texts agree as without
     (0.0004 against 0.0003, the LoRA moving the text by 0.24); and these images
     are easily moved: a strength of 1.001 for 1 moves the engine's by 0.3 to 2.0
     and the ONNX path's by 2.1 to 6.5. Both paths take every UNet layer of each
     file; the ONNX path has no last layer of the text encoder, which neither reads.
   - Not proven: the ONNX path's fused UNet weights against the engine's, number by
     number; `Warrior_Couture`, which PEFT refuses, has the parity cases only (cut
     by kind: 3.0 for its three-part layers, 4.2 for attention, 7.9 for text).
   - The cost: on SD 1.5 a fuse is 0.8 to 2.1 s and the kept originals 0.8 to
     2.0 GB; on SDXL JesscaTG changes 986 weights, nearly all the UNet and both
     text encoders: 10.4 s and 6.9 GB kept (6.5 GiB of memory left available), the
     run 38 s against the ONNX path's 30. Keeping only the changed weights saves
     next to nothing there; where the 10 s go is not measured.
   - Seen: no image for a LoRA cut from `Warrior_Couture` for the check, the VAE in
     fp16 again (`backlog.md`).
   Not run: two LoRAs together (`generate` takes one); a LoRA taken off and the
   first image again (each `generate` is its own engine: the window). Both on the
   toy model only.
   **img2img, built on 2026-12-19** (an Edit of an image as a whole; a mask and an
   extension are step 6's). The app reads the source, stretches it to the run's size
   as `encodeImage()` does and writes it in the run's folder as 8-bit RGB; the start
   step is `GenerationParams::baseStartStep` and the noise's seed `sd::editNoiseSeed`,
   as on the ONNX path. The engine's VAE reads it once for the job (the middle of what
   it reads, nothing drawn; in the VAE's own precision, fp16 on the card), each image
   starts from it under its noise at the start step's level and runs the steps left;
   the noise file holds those steps' noise only. The job has `source` and `start_step`
   (protocol 3) and a stage, `encoding_image`. At full strength the run starts from
   noise alone, under the Edit's seed, and no source is sent, as the ONNX loop does. A
   source that gives values that are not numbers in the VAE fails the job: the open
   question of the fp16 VAE (`backlog.md`) reaches the encode too, and no fp32 retry
   was added. Fix faces and Sharpen detail, which run on an image in memory, stay
   refused. On the toy models and the fake engine only. Owed on the card: the
   engine's Edit against the ONNX path's on hassaku and the SDXL model, at two
   strengths, and Euler a once.
   **Hires, latent and pixel, built on 2026-12-19** (the upscaler mode is the next
   point's; Sharpen detail, on an image in memory, stays refused). The app plans the
   pass as before (`planHires`, which no longer reads a loaded model: its size, its
   steps and start step, why it is not run on an Edit) and sends it as the job's
   `hires` (protocol 4) with the enlargement (`imagesize::coverOf`, in latent cells
   or pixels) and, for each image, the pass's noise from `sd::hiresNoiseSeed`, the
   ONNX path's stream. The engine runs the whole pass, nothing coming back to the
   app between the two (Guillaume, 2026-12-19): the latent resized (bilinear), or
   the image decoded, resized (bicubic) and read again by the VAE; then the pass
   as an Edit's, with the pass's size told to SDXL; a stage, `hires_denoising`,
   and the steps counted through both passes. The pixel mode's resize is not the
   ONNX path's number for number: in fp32 on the decoded image, where the ONNX
   path rounds to 8 bits first and resizes with OpenCV. On the toy models and the
   fake engine only. Owed on the card: both modes against the ONNX path on hassaku
   and the SDXL model, the times, the card's peak at the larger size; the fp16 VAE
   now decodes and reads at the first size and decodes at the larger one.
   **The upscalers, in two points (Guillaume, 2026-12-19): A, the upscaler in the
   engine and the Upscale action; B, the hires pass with an upscaler.** A built
   that day. Decided: `spandrel` reads an upscaler's file (0.4.2; it brings
   `torchvision` 0.29.2 and `einops`, pinned; on Windows `torchvision` is taken
   with torch from torch's CUDA index, which has the pair: `PythonEnvPlan`, never
   run there); the three shipped files are Real-ESRGAN's own `.pth`, converted
   once to safetensors by `scripts/fetch_upscalers.sh` (`engine/convert/upscaler.py`,
   `weights_only`), a user's `.pth` is not listed; the ONNX path keeps its
   upscaler from the `.onnx` file of the same name until step 8; the Upscale
   action still releases the image model first. A request, `upscale` (protocol
   5), with the app's plan (the tile starts and the blend's ramp, from
   `upscale::tileStarts` and `blendWeights`: `engine::upscaleOf`), a `tile`
   message, the upscaler loaded for the request. The catalog lists
   `.safetensors`. An upscaler of another scale than its description says is
   refused with the line to write, where the ONNX path warned and went on: the
   plan is made before the file is read. On the processor: the toy upscaler in
   the tests, and each of the three real files on an 80 x 48 image (their
   result reduced four times is the source to 1.6 to 4.3 of 255). Owed on the
   card: the three upscalers in half precision against the ONNX ones, the
   times, what each takes (the `vramMb` of the description files are ONNX
   Runtime's), and whether one fits beside a loaded model.
   **B built the same day:** the job's `hires` takes the mode `upscaler` with
   the upscaler's plan over the first pass's image (`engine::hiresOf` with an
   upscaler, protocol 6); the engine decodes the first pass, runs the upscaler
   beside the loaded model (or on the processor, `upscalerOnCpu`), brings its
   result to the pass (by area when it reduces, as the ONNX path's
   `resizeToPass`), reads it again with the VAE and runs the pass; a stage,
   `hires_upscaling`. The upscaler is loaded for each image and let go: not
   kept through a batch (to measure on the card, with whether it fits beside
   SDXL; the window's question before the run still reads ONNX Runtime's
   figures). Sharpen detail stays refused.
   **The latent preview, built on 2026-12-19.** A job says whether it wants
   it (`preview`, true when the run has a slot to fill: the window's); each
   `step` then carries the clean latent the step estimated, in half
   precision, as base64 in the line (Guillaume's choice over a file per step:
   nothing to remove, no file read while it is replaced on Windows; about 50
   kB a step at 512 x 768, 175 kB at 1024 x 1024), protocol 7. The app
   decodes it and draws it with `preview::toFrame`, as the ONNX path's; a
   second pass shows at its size. Not seen in the window: no real model runs
   on this box's processor. Owed on the card: the picture itself on both
   families, and a step's time with the preview against without.
6. **ControlNet**, **inpaint** (Paint), **outpaint** (Extend), **regions**, **Detail**
   (faces), the **LLM** with its release first.
   Measured first: DWPose, the depth model and the face detector on the CPU against
   CUDA (too slow there, they move into the engine); what the card keeps after
   `release`, with the C++ process's ONNX Runtime context beside it.
7. **Training**: the engine is stopped before a training starts and started again
   after it.
8. **What goes**, once every side-by-side check passes: the files the table marks
   "go" and the C++ files ported to Python; `src/sampling`'s math; the ONNX upscalers;
   the export scripts (`scripts/export_*.py`, `sdxl_export_onnx_models.py`,
   `verify_model.py`), onnxconverter-common and onnxsim from the requirements; the
   GPU-error exit; the ONNX Runtime invariants of `CLAUDE.md` written again for the
   engine.
9. **The goldens captured again**, and the rounding of `latentToImage` settled then
   (`roadmap.md`, "The window: what is left", open decisions); the golden harness on
   the engine; the runtime tests of `tests/runtime/` moved to the toy torch model.
10. **Windows, the release**: build, deploy to the app folder (`image-generation`), a
    QA pass (speed, and every feature of `docs/feature_guide.md`); `docs/import.md`,
    `docs/build_system.md`, `docs/feature_guide.md`, `docs/ui.md` (the engine's state
    in the frame, the import simpler, the latent hires limit gone); `roadmap.md`;
    `backlog.md`.

## Left as it is

- `export-dynamo` (steps 1 to 4 of the new export, `be87a25`, `27d7f6a`, `4e33daa`):
  kept, not merged (Guillaume, 2026-12-14).
