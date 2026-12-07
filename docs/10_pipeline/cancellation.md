# Cancellation System

ImageGenerator supports async cancellation during inference.

---

# Mechanism

Each generation runs on a `std::jthread` owned by `ImageGeneratorController`.  
`std::stop_token` (C++20) is passed through the call stack to `runPipeline`.  
A `std::stop_callback` registered at the top of `runPipeline` calls `ctx.run_opts.SetTerminate()`
**immediately** when `request_stop()` is called — no polling thread, no latency.

---

# Cancellation flow

1. User clicks Cancel → `ResultPanel::cancelToken` flag set, `generating = false`
2. Controller sees the flag in `handleEvent` → calls `generationThread_.request_stop()`
3. `std::stop_callback` fires synchronously → `ctx.run_opts.SetTerminate()`
4. ONNX UNet execution aborts with `Ort::Exception`
5. `runPipeline` catches it, checks `stopToken.stop_requested()` → logs cancellation
6. Thread exits, sets `generationDone`
7. `update()` joins the thread (instant — already done)

---

# Thread ownership and serialisation

`ImageGeneratorController` holds a single `std::jthread generationThread_`.  
Only one pipeline may ever be alive, and this is enforced explicitly — it is **not**
a property of `jthread` move-assignment (which constructs and *starts* the new thread
first, and only then stops/joins the old one, letting two pipelines overlap):

- `launchGeneration()` returns immediately while `generationThread_.joinable()`
  (a run is active, or still winding down after a cancel). `update()` joins the
  thread once `generationDone` is set, which re-enables Generate.
- `SettingsPanel::generateBusy` / `generateCancelling` (set by the controller each
  frame) draw the Generate button disabled as `Generating...` / `Cancelling...`,
  and clicks on it are ignored.
- `startGenerationTask()` still does an explicit `request_stop()` + `join()` before
  constructing a new thread, as defence in depth.

Why it matters: `ModelManager` keeps one resident model, so a second pipeline with a
different model/LoRA key would evict (destroy) the sessions the first is still
running on. This guarantees:

- Only one pipeline runs at a time
- No thread is ever abandoned (old detach() bug eliminated)
- No double model-load from concurrent threads

---

# Important exception

VAE is NOT affected by cancellation:
- uses its own run options, never `ctx.run_opts`: `Ort::RunOptions(nullptr)`, or, for the last decode of an image and the encode that starts a hires second pass with the shared CUDA pool, run options that carry only the pool's give-back (`memory.enable_memory_arena_shrinkage`; docs/00_overview/gpu_memory.md)
- cannot be terminated mid-run

---

# Reset behavior

Each run:
- `ModelManager::get()` resets `run_opts` before every call

Prevents stale termination flags from a previous cancelled run.

---

# Rules

- Do NOT pass `ctx.run_opts` to VAE `Run()` — the VAE uses `Ort::RunOptions{nullptr}`, or its own run options carrying only the pool's give-back, to stay uncancellable
- Do NOT reset `ctx.run_opts` manually inside `runPipeline()` — `ModelManager::get()` already does this before every run
- Do NOT use `std::atomic<bool>*` for cancellation — use the `std::stop_token` passed to `runPipeline`