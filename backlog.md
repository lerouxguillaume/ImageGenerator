# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`. Things that are
built but not checked yet are in `qa.md`.

## High Priority

- SDXL overflows the 12 GB card, and a run after the first can be many times slower
  (QA pass 14, J10, 2026-12-04; looked at on Linux CUDA on 2026-12-05). On Windows:
  `juggernautXL_ragnarokBy` with the mid-size ControlNet and hires at 1152 px, run after
  a LoRA run, an Edit and an inpainting run in the same app, took 9.8 s per step in the
  first pass and 12.1 s in the hires pass (6.9 minutes for one image, no error); the
  same settings in a freshly started app: 0.43 and 0.61 s per step, the same image.
  On Linux, in the window (nested display), same model and ControlNet, 25 steps, hires
  1.1 in latent mode:
  - QA's sequence (ControlNet, + LoRA, Edit, inpaint, then hires): the four first runs
    at 0.43 to 0.45 s per step, then the hires pass at 3.59 s per step, against 0.60 as
    the first run of a fresh app. The base pass stayed normal here.
  - No LoRA, Edit or inpaint is needed: the same hires run repeated in a fresh app gave
    0.60, 1.10, 1.43, 1.74 s per step in one session and 0.61, 0.71, 0.75, 0.83 in
    another with nothing changed (Windows held about 200 MiB of the card the first
    time, about 90 the second). Two plain runs in between brought it back to 1.08.
  - Without ControlNet the hires pass is slow every time, 1.6 to 1.9 s per step: the
    text encoders (about 3.3 GB) stay on the card.
  - The card reads 11.8 of 12 GB before every run after the first, whatever is loaded,
    so that reading tells nothing. RAM is not involved.
  So it is not a leak nor one feature: the sessions keep what they took (ONNX Runtime's
  default CUDA options, `SdLoader.cpp`), the card is at its limit from the first run,
  and about a hundred MiB decide whether a pass spills into shared memory. Tried on
  2026-12-05 and not kept:
  - pools that grow by what is asked for (`arena_extend_strategy` 1) on all sessions:
    much worse, base pass 6.7 s per step on a fresh first run;
  - memory given back after each VAE and text encoder run
    (`memory.enable_memory_arena_shrinkage`): 0.60, 0.59, 0.60, 0.86 on the repeated
    hires run and 1.20 without ControlNet, a gain inside the noise between sessions.
  Done on 2026-12-05 (`2f10aee`): the text encoders are released after the text is
  encoded in every SDXL run, and a run with the same prompts as the last one loads
  nothing. Measured headless on Linux, the build of before against the new one, three
  fresh runs each (docs/00_overview/gpu_memory.md): the hires pass without ControlNet
  goes from 1.82 to 0.50 s per step, the card from 11.9 to 7.9 GB during the steps of a
  plain run; a run with a ControlNet does not change (it already released them). Still
  open, and the reason this item stays: the slowdown of runs made one after the other
  in the same app (QA's sequence, the repeated hires run with a ControlNet) was not
  measured again: it needs the window, a headless process makes one run. With the same
  prompts the encoders are no longer loaded again between those runs; whether that
  was what pushed the card over is not known.
  Not tried: a give-back on the UNet and the ControlNet between the two passes, a
  limit per session, the cuDNN workspace options on all sessions (they may change
  pixels: goldens). A test has to be repeated over several sessions: one session
  proves nothing.
  Measured again in the window on Linux on 2026-12-05 (evening, `3eae7ab`, after the
  text encoder release), `juggernautXL_ragnarokBy`, 25 steps, the same prompt each time:
  - the full-size pose ControlNet (`control_sdxl_openpose`), 1024 × 1024, four runs in
    a row: 1.8 s per step on the first (70 s), then 7.9 s per step on the three others
    (199 s each). One headless run: 1.7 s per step. This is the worst case seen;
  - the session stays slow afterwards: the mid canny ControlNet with hires 1.1, run
    right after, took 5.6 s per step in the first pass and 7.8 s in the second (256 s);
  - the same mid ControlNet with hires 1.1 in a fresh app, four runs: first pass 0.44 to
    0.46 s per step, hires pass 2.06, 1.96, 1.96, 1.95 s per step, 42 s per run. So the
    drift from run to run is gone (the encoders are not loaded again), but the hires
    pass is at 2 s per step from the first run;
  - SDXL Detail in the window: 11 s per face against 6 s headless, the decode of each
    face taking 5.3 s (0.4 s headless);
  - SD 1.5 is hit too in a long session (several sizes, Edits, one hires run): the card
    stays at 10 to 12 GB, the hires pass at 768 px took 2.3 s per step (0.22 s fresh)
    and every 512 × 512 run with a ControlNet 0.95 s per step (29 s per image, 9 s
    fresh);
  - the meter read 11.9 GB during the steps of a plain SDXL run at full speed (0.37 s
    per step, decode 0.4 s), where the headless measurement gave 7.9 GB.
  QA pass 16 on Windows (2026-12-06, exe `d9dd39e`, RTX 4070 SUPER 12 GB, in the window)
  gives the same picture, with these figures:
  - a plain SDXL run: the meter reads 11.7 to 11.8 GB during the steps of the second and
    third runs, at full speed (0.38 s per step, decode 0.6 s); the 8 GB of the headless
    measurement is never seen in the window, on Windows either;
  - late in a long session everything is about ten times slower: SDXL Detail at 116 s per
    face against 8 s in a fresh app, SD 1.5 with canny at 512 px 1.7 s per step against
    0.13, the SD 1.5 hires pass at 768 px 2.6 to 3.3 s per step. A restart brings it back;
  - new: after one run at a typed 1536 × 1024 (0.68 s per step, decode 10.3 s) the VAE
    decode of every 1024 px image stays at 6.7 to 8 s until the app is closed, against
    0.6 s before it. So the decoder keeps what it took for the large size;
  - the mid canny ControlNet with hires 1.1 at the end of the pass 14 sequence: first
    pass 0.59 s per step, hires pass 4.4 s, 95 s in all, no error;
  - the full-size pose ControlNet, four runs in a row in a fresh app: 0.59 s per step
    each, no slowdown (Linux gave 1.8 then 7.9).
  Decided 2026-12-06: sessions that give back what they took, planned in `roadmap.md`
  ("GPU memory: sessions that give back what they took"); no patch in the meantime.
  QA pass 17 on Windows (2026-12-06, exe `0b7c5d0`, `qa-report-17/report.md`, J1 and J4;
  logs read the same night, `qa-report-17/logs/session7_J1.log`, `session8_J.log`):
  - after an out-of-memory error the app cannot generate until it is restarted. The
    sequence: `juggernautXL_ragnarokBy` with the Lightning LoRA, hires 1.5 in Upscaler
    mode (out of memory in the second pass at 1536 px), then 1.2 in Pixel mode (out of
    memory), then 1.1, then hires off at 1024 px: both fail in the same second with
    `CUBLAS failure 1: CUBLAS_STATUS_NOT_INITIALIZED`. What the log shows: each of
    these runs is a cache hit (the same sessions, nothing loaded), the card reads 11.9
    then 12.0 of 12.0 GB at their start, and the failure is in the UNet's first run.
    So the UNet's session keeps all it took for the 1536 px try, and nothing is left
    for what a run needs at its start. Very likely: each generation runs on a new
    thread, and ONNX Runtime opens its cuBLAS and cuDNN handles once per thread
    (`cuda_execution_provider.cc:228`, to confirm in its source); they need a little
    memory and get none. The doc said "the model stays cached and the next run works":
    not when the failed run filled the card. Built that night, not seen on a card
    (`qa.md`): the model is dropped from the cache after an out-of-memory error, so
    that the next run loads it again (15 to 35 s) on an empty card, and the message
    of a run that cannot start is plain;
  - not a fault of its own: the report's "the card stays at 11.9 GB after a change of
    model". The 11.9 GB line of the log is written before the old model is dropped,
    and the SD 1.5 runs that follow (canny at 768 × 512) fill the card by themselves,
    as known (first Medium item): 5 s decodes on every run, in a fresh app too;
  - SD 1.5 with canny at 768 × 512 and hires 1.2 in Pixel mode (896 × 640) runs out of
    memory at the VAE decode in a fresh app (0.6 GB used at start) and headless: a
    587 MB buffer at `/decoder/up_blocks.2/upsamplers.0/conv/Conv`, after a second
    pass of 43.8 s.
  Baseline with several runs in one process (2026-12-07, `c23e39b`, Linux CUDA,
  `--headless-sequence`, docs/90_debug/golden_harness.md; `juggernautXL_ragnarokBy`,
  25 steps, 3 fresh sessions per file, the sessions within a few % of each other):
  - `sdxl_canny_mid_hires.txt` (mid canny, hires 1.1 latent, 4 runs): first pass 0.42 to
    0.43 s per step, hires pass 0.58, decode 8.8 to 10.6 s, the same on every run;
  - `sdxl_pose_full.txt` (full-size pose, 1024 px, 4 runs): 1.71 to 1.75 s per step,
    decode 7.8 s, the same on every run;
  - `sdxl_large_then_1024.txt`: a 1024 run (0.36 s per step, decode 0.5 to 0.7 s), then
    1536 × 1024 (10.8 s per step, 274 s), then three 1024 runs at 0.36 s per step and a
    decode of 4.8 s each, in all three sessions;
  - the card is at 12.2 GB from the end of the first run in every file.
  So, headless: no drift from run to run (the window's 1.8 then 7.9 s per step with the
  pose ControlNet and the hires pass at 2 s are not seen; they come from the window or
  from what Windows held on the card); the decode is slow with a ControlNet from the
  first run; and the decoder keeps what the large run took (QA pass 16) is reproduced.
  Tried on 2026-12-07 and not kept (step 2 of the roadmap, "A"): the VAE decoder and
  encoder built for each decode / encode (about 90 to 170 ms) and dropped after it, on
  CUDA. Same three files, 3 sessions each:
  - canny mid + hires: decode 10.7 to 11.1 s (8.8 to 10.6 before), steps a little slower;
  - pose: erratic, 1.75 to 3.36 s per step and a decode of 1.0 to 8.8 s, by session and run;
  - the 1536 × 1024 run at 1.6 to 1.7 s per step (52 to 57 s, against 274 s), but its
    decode 13 to 14 s and every 1024 decode after it 8.7 s (4.8 before).
  The card stays full: the room the decoder gives back goes to whichever session asks
  next, and the UNet's pool, grown to the large size, keeps it. The session that keeps
  the most is the UNet's (with the ControlNet when there is one), not the decoder's;
  rebuilding the decoder only helps once the UNet gives room back.
  Tried on 2026-12-07 and not kept (roadmap step 4, first part): the UNet and the
  ControlNet give back their pool's unused memory after the last step of each pass
  (`memory.enable_memory_arena_shrinkage` on a second run options, about 20 ms). SD 1.5
  smoke: the 768 px hires decode 0.35 s (2.5 to 3.2 before). SDXL, same three files:
  - canny mid + hires: run 1 decode 2.1 to 2.8 s (9 to 10 before), then run 2 at 7.1 to
    8.0 s per step (200 to 236 s), runs 3 and 4 at 0.8 to 1.9 / 1.3 to 2.5 s per step;
    1124 s for the 3 sessions against 395;
  - pose: run 2 at 11.2 to 12.1 s per step (about 307 s), runs 3 and 4 at 1.44 to 1.63 s
    per step with a decode of 1.5 to 3.7 s (1.72 and 7.8 before); 1367 s against 675;
  - 1024, 1536 × 1024, 1024: the large run unchanged (11.1 to 11.3 s per step), the 1024
    decodes after it 5.6 to 7.2 s (4.8 before); 1061 s against 1022.
  What one session gives back the decoder and the ControlNet take, and the UNet cannot
  grow back on the next run. With A and this, the conclusion: each session keeps a pool
  of its own and they take the room from each other; moving the room changes who
  spills, not that one does. Next: one pool shared by all the sessions (roadmap step 5).
  Done on 2026-12-07: one CUDA pool shared by all the sessions of a model
  (`SdLoader.cpp`; docs/00_overview/gpu_memory.md, "One pool for the sessions"). A
  probe first, two sessions of the SDXL decoder in one env: the second decode took
  +4.2 GB with a pool per session, +12 MiB with the shared one. Same three files, 3
  sessions each, against the baseline:
  - canny mid + hires: steps unchanged (0.44 / 0.60 s), decode 1.5 to 2.0 s (8.8 to
    10.6), 20.3 s per run after the first (27.7); 283 s against 395;
  - pose: 0.56 to 0.58 s per step (1.71 to 1.75; Windows had 0.59), decode 1.5 to 1.8 s
    (7.8), 16.6 s per run (51.8); 256 s against 675;
  - 1536 × 1024 at 1.26 to 1.37 s per step, 37 to 39 s (274 s), its decode 5.7 to 7.0 s;
    the 1024 runs after it 11.5 to 11.9 s with a decode of 2.2 to 2.7 s (13.9 and 4.8);
    280 s against 1022;
  - no run slower than the baseline, no drift, the sessions within a few %; model load
    9 to 11 s (14 to 23). SD 1.5 smoke: the 768 px hires decode 0.39 s (2.5 to 3.2), the
    card at 10.0 GB at its peak (12.2). Golden `verify` SD 1.5 and SDXL: all exact.
  Done on 2026-12-07: the shared pool gives its free memory back to the driver
  (`memory.enable_memory_arena_shrinkage` = `gpu:0` on the run options) after the last
  decode of each image and after the VAE encode that starts a hires second pass
  (`SdVae.hpp`; docs/00_overview/gpu_memory.md). Same three files, 3 sessions each,
  against the shared pool alone: canny mid + hires 20.8 s per run after the first
  (20.3, 2 to 3 % slower, the end-of-image give-back); 1536 × 1024 at 0.66 s per step
  with a 2.4 s decode (1.26 to 1.37 and 5.7 to 7.0), the 1024 decodes after it 0.44 s
  (2.2 to 2.7); 216 s against 280. Golden `verify` SD 1.5 and SDXL: all exact.
  Tried on 2026-12-07 and not kept (roadmap step 6): the weights outside the pool
  (`session.use_device_allocator_for_initializers` = 1 on `ctx.session_opts`), against
  the give-back above, 3 sessions per file. SD 1.5 sizes: the card 3.5 GB after a run
  (3.9), the 768 × 1152 second pass 6.15 s per step (6.4 to 6.9), but 1024 × 1024 at
  1.01 s per step plain and in a hires second pass (0.6). SDXL: steps unchanged, every
  decode slower (canny mid + hires 2.0 s against 1.56, pose 2.3 to 2.5 against 1.6 to
  1.8 and 3.9 on the first run, 1536 × 1024 3.8 against 2.4); the card after a run 7.2
  GB with canny (8.0), 9.4 with pose (9.1). So the weights were not what slowed the
  768 × 1152 pass, and freeing the text encoders' room changed nothing measurable.
  What this item still holds: Windows (QA, `qa.md`), the runs in the window (QA's
  sequence of pass 14), the decode at 1536 px (2.4 s against 0.4 at 1024: roadmap step
  3, the tiled decode), and the SD 1.5 second passes around 1152 × 768 (Medium items).

## Medium Priority

- Hires with ControlNet is slow above about 640 px on a 12 GB card (2026-12-04, SD 1.5):
  2.8 s per step of the hires pass at 768 px in pixel mode, against 0.28 s without
  ControlNet; 0.9 s in latent mode; 0.2 s at 640 px. The image is right. The card reads
  full during the pass, so memory is the likely cause; two settings on the ControlNet's
  session changed nothing. What was measured and what was not tried:
  docs/10_pipeline/controlnet.md, "Open".
  A plain run is hit too (QA pass 15; reproduced on Linux CUDA, 2026-12-05): SD 1.5 with
  a ControlNet at 512 × 768 or 768 × 512, two of the five named sizes, runs at 0.9 s per
  step with a 6 s decode and the card full (11.7 GB), against 0.12 s at 512 × 512; SDXL
  with the full-size pose ControlNet at 832 × 1216 fills the card as well. Taking memory
  as asked for instead of rounded up, on every session, brings the SD 1.5 run back to
  0.2 s with the same image, but makes the SDXL run six times slower (10.7 s per step)
  and does not help the hires passes: not kept. To decide: that option for SD 1.5 only
  (a patch for the two sizes), or sessions giving back what they took (the fix for the
  hires and SDXL cases too, a larger piece of work).
  Measured again on 2026-12-07 with one memory pool for the sessions (`d6bd10e`,
  `scripts/golden/sequences/medium_*.txt`, 3 sessions, Linux CUDA): 512 × 768 and
  768 × 512 with canny at 0.20 s per step, decode 0.25 s (fixed). Hires 1.5 from 512
  with canny, alone in a fresh process: 0.34 s per step in Latent mode (0.9). In the
  file, after other runs: 3.2 to 3.4 s per step in Pixel and Latent mode, and 768 × 512
  with hires 1.5 (1152 × 768) ends instead of running out of memory but at 18 to 22 s
  per step. SDXL, full-size pose at 832 × 1216: 0.85 s per step, decode 1.5 s.
  With the pool giving its memory back at the end of each image (2026-12-07, same
  file, 3 sessions): hires 1.5 from 512 with canny at 0.34 s per step in Pixel and
  Latent mode, decode 0.4 s; 627 s for the file against 1186. Left: 768 × 512 with
  hires 1.5 (1152 × 768) at 11.3 s per step, decode 8.4 s (the item below, the same
  size); the give-back after the hires encode was not run on this file.
- A ControlNet at full strength flattens a few-step image (QA pass 15, E5; reproduced on
  Linux CUDA, 2026-12-05): `juggernautXL_ragnarokBy` with the Lightning 4-step LoRA,
  Euler / SGM uniform, 4 steps, `control_sdxl_canny_mid`, `a house`, seed 42. At CFG 1
  and strength 1.0 the image is an even textured surface with the lines barely embossed
  (final latent within ±1.7, against ±2.6 without ControlNet); at 0.75 a house in grey
  sepia; at 0.5 a normal house in colour. CFG 2 at strength 1.0 gives a grey house, and
  the full-size `control_sdxl_canny` a flat beige with the lines only. So the one UNet
  run per step feeds the ControlNet correctly (0.5 is right) and the strength is what
  flattens. Not checked: what a reference implementation gives at strength 1.0 with
  this LoRA, the pose and depth ControlNets, the Lightning model without the LoRA, the
  LCM LoRA on SD 1.5 (QA's canny run there gave a house "like flat paper"). To decide
  Decided 2026-12-06, not run: first the same case in diffusers at strength 1.0 and 0.5
  (the reference). Flat there too: a note on the CONTROLNET card when a ControlNet is
  on with few steps and a high strength ("try a strength near 0.5"). A proper house
  there: a fault in the app's run, to look for.
- Hires on a base that is not square runs out of GPU memory on SD 1.5 (2026-12-05,
  Linux CUDA, 12 GB, found with the image sizes): Portrait (512 × 768) at scale 1.5
  gives a second pass at 768 × 1152 that runs at 9 s per step and then fails at the VAE
  decode, in Pixel and in Latent mode; the user waits about 100 s for the error. At 1.25
  (640 × 960) it ends, at 4.5 s per step. The square base at scale 2 (1024 × 1024, more
  pixels) ends at 7 s per step, and a plain run at 1024 × 1024 is at 1.6 s per step. So
  the second pass is several times slower than a run at its size from the start: what
  the UNet took for the base size is not used again for the hires size, and a larger
  base leaves less. The same family as the High item (sessions keep what they took).
  Not tried: giving the UNet's memory back between the two passes. Until then nothing
  stops the user: no ceiling on the SD 1.5 hires scale by base size. SDXL not run.
  docs/10_pipeline/image_size.md, "Open".
  Windows too, with a ControlNet (QA pass 16, B13): 768 × 512 with canny and hires 1.5
  (1152 × 768) stops with "Out of GPU memory" on an allocation of 3 GB.
  Decided 2026-12-06, built the same day (seen in QA pass 17): no ceiling; a line
  under the hires slider gives the size of the second pass and becomes a warning
  ("slow, may run out of memory") on SD 1.5 above 768 × 768 pixels when the card has
  12 GB or less (docs/10_pipeline/image_size.md). The run itself is as before: the
  item stays until the sessions give memory back (`roadmap.md`), and the warning is to
  loosen or remove then. Not covered by the warning: the same pass with a ControlNet,
  slow from 768 × 768 (the first Medium item), and SDXL.
  Measured again on 2026-12-07 with one memory pool for the sessions (`d6bd10e`,
  `scripts/golden/sequences/medium_*.txt`, 3 sessions, Linux CUDA): in the
  file's order, 512 × 768 with hires 1.5 ends at 9.4 s per step (out of memory before),
  1.25 at 0.24 s per step (4.5); 512 with hires 2 runs out of memory right after it.
  Alone in a fresh process the hires 2 run ends at 2.35 s per step, decode 0.62 s (7 s
  per step before). The build from before the pool (`be4e29c`, the same file, one
  session) fails at the same run, and at the hires 1.5 one too: not new. So a large
  run leaves the pool full of blocks of its own sizes, and the next run of another
  shape cannot find room.
  With the pool giving its memory back (2026-12-07, same file, 3 sessions; the High
  item): at the end of each image only, the hires 1.25 run after the 1.5 one went to
  2.8 to 3.1 s per step (0.24) and the hires 2 run ended at 2.5; also after the VAE
  encode that starts the second pass: hires 1.25 at 0.25 s per step, hires 2 at 0.58
  to 0.62 (a plain 1024 × 1024 run: 0.59), no run out of memory, about 155 s for the
  file against 205. So the slow second passes came from what the decode and the encode
  at the large size left in the pool, not from the UNet at that size.
  Left: 512 × 768 with hires 1.5 (768 × 1152), the first run of the file, at 6.4 to 6.9
  s per step with a 9 s decode, where a 1024 × 1024 second pass with more pixels runs
  at 0.6. The weights outside the pool did not fix it (High item, step 6). Next: that
  run made twice in one process (`roadmap.md`, GPU memory, before step 7). The warning
  under the hires slider stays until this case is fixed.
- An SDXL extension to 1536 × 1024 is at about 10 s per step (2026-12-06, Linux CUDA,
  `juggernautXL_ragnarokBy`, 1024 × 1024 and 512 px on the right, a fresh process): 188 s
  for 18 steps, against 0.66 s per step for a plain run at that size; the decode took
  10.7 s. The image is right. Not measured where the memory goes; very likely the card
  overflowing once the VAE encoder has run at that size too (the family of the High
  item, and of the SD 1.5 VAE encoder warmed up at 1024 × 1024 in image_size.md). To
  try: an Edit of a 1536 × 1024 image without an extension (if as slow, it is the size
  of an Edit, not outpainting), and the VAE encoder released before the steps.
  Measured again on 2026-12-07 with one memory pool for the sessions (`d6bd10e`,
  `scripts/golden/sequences/medium_*.txt`, 3 sessions, Linux CUDA): 1.26
  s per step (about 10), decode 5.7 s (10.7). The decode is what is left: the tiled
  decode (roadmap).
- Large sizes are slow on 12 GB (2026-12-05, same runs): SD 1.5 at 1024 × 1024 is at
  1.6 s per step with a 16 s decode, 1024 × 576 has a 9 s decode, SDXL at 1536 × 1024 a
  10 s decode. They are allowed (the limits are the family's, not the card's).
  Decided 2026-12-06: no warning on the SIZE card for now; it waits for the sessions
  that give memory back and the decode in tiles (`roadmap.md`, "GPU memory: sessions
  that give back what they took"), which should make most of these sizes fast.
  Measured again on 2026-12-07 with one memory pool for the sessions (`d6bd10e`,
  `scripts/golden/sequences/medium_*.txt`, 3 sessions, Linux CUDA): SD 1.5 at
  1024 × 1024 1.37 s per step with a 0.65 s decode (1.6 and 16 s); 1024 × 576 a 0.35 s
  decode (9 s); SDXL at 1536 × 1024 1.26 s per step, decode 5.7 to 7 s (10 s).
  With the pool giving its memory back (2026-12-07): SD 1.5 at 1024 × 1024 0.58 to 0.63
  s per step, decode 0.66 s; SDXL at 1536 × 1024 0.66 s per step, decode 2.4 s. Left:
  that SDXL decode (the tiled decode, `roadmap.md`), and Windows.
- The VAE decode of an SDXL hires image still runs with the card full (2026-12-05,
  Linux CUDA, hires 1.1 in latent mode, 1126 px): 5.9 s without ControlNet, 9.5 s with
  the mid-size one, where the decode of a plain 1024 px image is now 0.4 to 0.6 s (it
  was 8 s before the text encoders were released in every run, `2f10aee`). The card is
  at 11.9 GB when it starts: the UNet keeps what it took for the hires size. Not tried:
  giving that memory back before the decode. docs/00_overview/gpu_memory.md.
  Measured again on 2026-12-07 with one memory pool for the sessions (`d6bd10e`,
  `scripts/golden/sequences/medium_*.txt`, 3 sessions, Linux CUDA): hires pass
  0.52 s per step, decode 2.3 s without ControlNet (5.9); 1.5 to 2.0 s with the mid one
  (9.5, the High item's files). With the give-back (2026-12-07): 1.5 to 1.7 s with the
  mid one; without ControlNet not measured again. Left: that case, and Windows.
- `a knight BREAK a castle at night` gives a castle and no knight (QA pass 14, H3):
  three seeds on SD 1.5, one on SDXL. The count and the chunks are right (`6 tokens, 2
  chunks`, "a knight" then "a castle at night"). Looked at on Linux CUDA on 2026-12-05
  (`perfectdeliberate_v5SD15`, 25 steps, seeds 1, 2 and 3643773663820964516), knights
  out of three images: `a knight BREAK a castle at night` 0, `a knight, a castle at
  night` 2, `a castle at night BREAK a knight` 0, `a castle at night, a knight` 0.
  The two `BREAK` orders give the same image (0.4 to 1.1 on 255 apart on average): the
  UNet does not know the order of the chunks. So the knight is fragile in this prompt
  with or without `BREAK` (it only shows when it comes first in one chunk), and
  `BREAK` takes away that first place. Nothing points at the cutting or the encoding;
  what is not known is whether the reference gives the same (no PyTorch or A1111
  image was made). The check itself was a poor one: a prompt whose two subjects both
  show without `BREAK`, in either order, would say more.
  Decided 2026-12-06, not run: one comparison with the reference on SD 1.5, a prompt in
  two chunks run in diffusers with the chunks encoded apart and put end to end (as
  A1111 does); the app's image has to match it as a one-chunk prompt does (0.6 on 255).
  It checks the joining of the chunks for every long prompt, not only this one.
- An import fails behind an antivirus that scans HTTPS (QA pass 14, C2, Avast): the
  first import of an architecture fetches a small config from huggingface.co
  (`scripts/export_env.py`, `load_single_file_pipeline`; later imports use the local
  cache), the request fails with CERTIFICATE_VERIFY_FAILED and the dialog says "Export
  failed (exit 1) ... Can't load config for ..." after 36 s. The same would happen with
  no network. Idea: ship those config files with the app so that no import goes online.
- Hires with an SDXL ControlNet (QA pass 14, J10): with a prompt that names something
  else than the control image (a lighthouse on the outline of a cat), the hires pass at
  1152 px turns the subject into a see-through shape with green and red lines along the
  edges; the image without hires, same seed, has a solid subject (and already some red
  lines). The hires pass enlarges the edge image, it does not detect the edges again.
  One image only; not tried with a prompt that agrees with the control image.
- Inpainting a plain area (QA pass 14, J10 and H7): painting over sky leaves a hazy
  patch with visible bands or a soft rectangle where the strokes were, and what the
  prompt asks for may not appear. Replacing an object (F4, F10) blends well.
- The app's SDXL image is far from PyTorch's (2026-12-04): 11.8 on 255 on average,
  53 % of the pixels within 8, for `juggernautXL_ragnarokBy` at 10 steps, where SD 1.5
  gives 0.6 and 99 %. It is the same picture with other colours and details. The
  latents of the steps stay close (means equal to 0.002), which points at what follows
  them (the fp16 VAE decode) or at fp16 drift in the UNet; neither was looked at. The
  reference is `scripts/golden/pytorch_reference_sdxl.py`, itself new and checked
  against nothing else. docs/10_pipeline/controlnet.md, "SDXL".
  Decided 2026-12-06, not started: locate the gap, after the reference run of the
  few-step ControlNet item (it uses the same script). The final latent of the app
  decoded by the reference, and the reverse: the pair that matches names the half at
  fault. First, read-only: which VAE decoder an import ends up with, and whether the
  harness can save and load that latent.
- LoCon LoRAs (convolution layers): supported since 2026-12-03, partly verified.
  (docs/30_lora/lora_matching.md, lora_key_format.md) Convolution base weights are read
  from the model's own data file, so no re-import is needed. Checked with one file,
  `Warrior_Couture.safetensors` (SD 1.5, LyCORIS three-part convolutions), on the Linux
  CUDA build and on Windows (QA pass 12, F1): 278 of 278 UNet layers applied, 64 base
  weights read, clean image. Not checked:
  - the values against a reference implementation (PyTorch run with the same file); the
    three-part formula is only tested against the sum written out;
  - a LoCon in the plain form (kernel in `down`), and any SDXL LoCon: no such file yet;
    the translation of the LDM resnet / sampler names has run in the domain tests only.
  LoHa and LoKr are not applied; the log names them.
  Memory while a LoRA is merged (docs/30_lora/lora_caching.md): the base weights are
  freed before the session is built and the merged tensors are not copied. The SDXL LoRA
  run peaks at 9.5 GB for the app on Linux and at 9.3 GB of working set on Windows (QA
  pass 12, F3: 722 of 722, three `base weights released` lines). Not explained: the app
  stays at about 9.3 GB once the merged tensors are released; on Windows the same run
  peaks at 19.4 GB of private bytes and takes 123 s against about 50 s on Linux, 61 s of
  it loading the UNet with the LoRA.

- The Lightning LoRA with a painted mask fills the area with flat grey (2026-12-05,
  headless, `juggernautXL_ragnarokBy` + `sdxl_lightning_4step_lora`, Euler, SGM
  uniform, 4 steps, CFG 1, strength 0.9, default fill). The same LoRA with an Edit, with
  hires or alone gives a clean image; the LCM LoRA on SD 1.5 with a mask too. Not
  looked at: more steps, another strength, "surroundings".

- The graded soft edge, run headless on Linux CUDA on 2026-12-06 with the sources,
  masks, prompts and seeds of QA pass 16 (B1, B4, B5, B6, and D5 as a headless run),
  compared with the images of the pass. Better: the object drawn across the join is
  whole where it was ghosted (the vase of B1 right is now a stack of books, the lemons
  of the SDXL extension are solid); less of the source changes (the changed band goes
  from 38-41 px to 28-31 px on SD 1.5 and from 54 to 42 px on SDXL, the mean difference
  on the source part from 0.4-1.7 to 0.2-1.5). As before: `--mask-feather 0` (0.15 on
  255 from the Windows file), the same run twice (same file). What is not right:
  - SD 1.5, extension on the left (256 px, and 256 left with 128 right): the table
    ends exactly at the join and another piece of furniture starts beside it. The new
    part does not continue the scene, it starts its own. In the pass the table went on
    for a while with a ghosted book on it. Two images, one seed;
  - SD 1.5, extension on the right, with or without a mask: the wall changes tone
    along a straight vertical line at the join (it reads as a corner of the room).
    The pass 16 image had it too; D5 named it. SDXL has a faint lighter band there;
  - SD 1.5, bottom: the table top of the source fades into the wall where the new
    table under it is narrower (in the pass too);
  - SD 1.5, a painted mask with `--mask-feather 32`, "a small potted cactus": the
    saucer is cut along the straight lower edge of the mask and smeared under it, with
    DPM++ 2M and with Euler / Normal; Euler a gives a whole pot. The pass 16 image had
    a whole pot with a faded lower edge: not better here;
  - the fills at 0.75 are as in the pass (no apple with "original", a square patch
    with "surroundings" and with a colour, the hatched grain with noise); at 0.95 the
    four give a round apple, no longer cut square, on a small plate or plank.
  Also seen: SDXL with the Lightning LoRA, 4 steps, a painted mask, strength 0.9,
  feather 32 gave a clean image (an agave in a blue pot), where the item above found
  flat grey with the default edge on 2026-12-05; the default edge was not run again.
  That run peaked at 10.7 GB for the app, 4.4 GiB of RAM left.
  The sheets are not kept in the repository.
  QA pass 17 on Windows (2026-12-06, headless and in the window, `qa-report-17/img/`)
  saw the same: no ghost at the join of any extension (SD 1.5 and SDXL), the source
  changed over 30 to 35 px along the join only. And the same faults: the table ending
  at the join on the left, the straight change of tone in the wall on the right, and
  in the window a bottom extension where the sweater ends on a straight line and
  another garment starts (E1). On a painted mask it is not better than pass 16, and
  worse at 32 px: the default edge (8 px) leaves a straight cut through hair and a pot
  rim, a mast half see-through at the edge of the area and a smeared sleeve (A3, B4);
  32 px adds a rim that fades out along the mask's edge, where pass 16 had a whole
  pot; in the window the quay inside the mask comes out as a lighter rectangle with
  straight edges (E3), and with a mask and a side at once the area has a dark smudge
  along its top (E2). The asked object ("a small green rowing boat") was a boat of
  another colour each time. To decide: the next level in `roadmap.md` (an inpainting
  ControlNet), or the edge of a painted mask put back as it was in pass 16 while the
  extensions keep the graded one.

From QA pass 17 (2026-12-06, exe `0b7c5d0`, `qa-report-17/report.md`, all sections run
on Windows). The fixes written after pass 16 passed, but for the soft edge on a painted
mask (above) and the points here. Fixed the same night, their checks in `qa.md`: the
progress bar of an Edit with hires on, the image selected after a cancelled batch, the
warning under the hires slider (its colour, and SDXL), the `.bak` of a broken file, and
a plain message for the run that cannot start on a full card. Also fixed (decided
2026-12-06): the second pass of hires squashed an image that is not square by up to 7 %
at some scales (768 × 512 at 1.2 stretched to 896 × 640); it is now cut, not stretched.

- A `registry.json.corrupt` of an earlier repair is overwritten by the next one (I4);
  the same for `config.json` and `presets.json`. A rare repair twice.
- Pose ControlNet, headless, `knight_512.png`: the image has white strips about 15 px
  wide at its left and right edges, with or without `--control-pose` (B6). Not looked
  at; pass 16's pose images are to compare.
- A depth ControlNet with a square photo on a 3:2 or 2:3 size: the black bars of the
  control image come out as flat bands in the image (dark brown, beige), where canny
  fills them with scene (J3). Black is "far" for a depth ControlNet, so it draws
  nothing there. To decide: the photo cropped to the size in place of bars for depth,
  or the bars filled with the depth of the photo's edge.
- Small, each seen once:
  - right after a start the Generate screen shows "(no models — import one from the
    menu)" and "GPU memory: not detected" for 20 to 35 s, then the models come;
  - at the narrowest and lowest window the Info rows are cut after STEPS; the QA
    tool's wheel reaches nothing, so whether they scroll there was not seen;
  - the folder chooser of Settings opens at the root of the tree, not on the folder
    of the field; the file choosers share one last folder;
  - a LoRA file given to the import dialog shows "SD 1.5 · F16 (auto-detected)"
    before it is refused ("LoRA adapters are not supported in this import flow");
  - with a chooser open, the `×` of the app's window does nothing and says nothing;
  - the Edit card names the fill row "The painted area starts from" or "The added
    part starts from"; after a Clear mask with a side chosen it showed the first;
  - Info on a hires image made with "Upscaler on the processor" does not say it ran
    on the processor;
  - the log's paths mix `/` and `\` on Windows;
  - with nothing selected, a file that appears in the output folder becomes the
    selected image (to decide whether that is wanted).

From QA pass 16 (2026-12-06, exe `d9dd39e`, `qa-report-16/report.md`, all sections run on
Windows).

- The model list rebuilt from the folders after a broken `registry.json` loses its dates
  and its order (M7): every `importedAt` is set to the day of the rebuild and the list
  comes back in alphabetical order. A rare repair.
- The fills of a painted area (B6, headless, an apple asked in a square mask): at 0.75
  a colour gives the subject in that tone; noise gives new content with a visible
  hatched grain; "surroundings" leaves a square patch. At 0.95 the four fills give the
  subject, and its outline is the straight edges of the mask. In the window, noise at
  strength 0.25 leaves raw noise in the area (F1): a low strength with that fill
  cannot work; the card now says so under 0.90 (seen in pass 17).
- Detail redraws things that are not faces, and a LoRA image's face comes out pale:
  the windows of a farmhouse were read as a face (score 0.38) and redrawn (I5), and the
  same image gives "1 person, 5 body joints" to the pose detector (J4); the helmet of
  pass 14 had 0.51. On an image made with a LoRA at 0.6 the redrawn face is paler,
  lower in contrast and hazier than the rest, with no seam (I3; the log says the LoRA
  is applied). On three people one face lost its stubble (I1).
  Decided 2026-12-06: a face detector of its own with a confidence slider
  (`roadmap.md`, the detailer); nothing is tuned until then.

## Before a release

- The DirectML build is not supported for now (decided 2026-12-06). Only the CUDA build
  is tested: no QA pass has run a DirectML build, and it is left out of the passes.
  `scripts/build-windows.sh` without `--cuda` still makes one, and its code is still
  edited with the rest, compiled and never run: the processor fallback of the UNet now
  takes the same input list as the run on the card, and the ControlNet's session uses
  the UNet's options. Before the app is given to anyone without an NVIDIA card, make
  that build and run on it: an SD 1.5 generation; one with `--controlnet <folder>
  --control-image <edges.png>`; a run where the UNet fails on the card, to see the
  fallback to the processor (docs/10_pipeline/gpu_fallback.md); the window. Known
  limits: the VAE decoder and the SDXL UNet run on the processor.

## Low Priority

From QA pass 16 (2026-12-06, `qa-report-16/report.md`, "Unexpected").

- The CONTROLNET card keeps one ControlNet over a restart, not one per family (C7): the
  pass started on an SDXL model with the canny ControlNet saved, chose an SD 1.5 model,
  and the card went to the first SD 1.5 one (depth), which then replaced the SDXL
  choice in `config.json`. In a session each family keeps its own.
- The Edit strength slider read 0.55 while the log said `strength=0.500000` and step
  12 of 25 (K2). Not explained by the code: the slider's text and the run take the same
  value, and 0.55 would start at step 11. The QA tool's clicks moved sliders more than
  once in that section; to look at again if it is seen by hand.
- Recolour: a dark colour comes out lighter than typed (`#1a2f6b` gives a periwinkle),
  because the lightness of the area is kept (F1). Whoever types a dark colour does not
  get it. To look at: a way to follow the lightness of the typed colour too (a switch,
  or a part of it), without losing the folds and the light.

From QA pass 15 (2026-12-05, exe `bbf74e8`, `qa-report-15/report.md`); the two larger
findings are under Medium.

- SDXL decode: 1.0 s at 1024 × 1024 against 0.33 s at the other 1-megapixel sizes
  (832 × 1216, 1216 × 832, 768 × 1344, 1344 × 768), on Windows, in every square run of
  the pass. Not looked at. Pass 16 (B17): 1143 ms against 338 ms.

From QA pass 14 (2026-12-04); the report's own list is "Unexpected" in
`qa-report-14/report.md`.

- Info: the MODEL row loses its underscore (`perfectdeliberate  v5SD15`) at some
  positions, seen with a NEGATIVE block above it in a 1920 x 1009 window (B2); the
  LORA row of the same column is right. Texts are already drawn on whole pixels (the
  fix after pass 13), so that was not the cause. Cause not found.
- With a LoRA and an 83-token prompt on SD 1.5 the LoRA's subject did not show, where
  it shows with a short prompt (H6). The LoRA is applied (the image changes); the same
  prompt without it has no such subject either. One prompt only.
- ControlNet card: the edge preview is very noisy on fur or carpet (E1).
- The "a knight" chip under the Classic field was clipped (B3). Not explained: the
  chips are kept to two rows on purpose and a chip wider than the card is drawn past
  its edge, but this one is short. The capture has to be looked at.
- Detailer: on an image of three knights one helmet was taken for a face (score 0.51)
  and redrawn.
- Live preview on SDXL: the colours are greyer than the final image (the composition
  is right).
