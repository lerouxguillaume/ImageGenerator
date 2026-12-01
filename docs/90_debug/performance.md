# Performance Notes

---

# Cold start cost

- first model load triggers JIT compilation

---

# Cache impact

ModelManager drastically reduces:
- ONNX load time
- GPU kernel initialization

---

# Slow first image

Expected due to:
- warmup
- graph compilation

Warmup shapes (`SdLoader.cpp::warmupSession`): on a CUDA session the UNet is
warmed up at the real latent size and the VAE encoder at the real image size, so
cuDNN's per-shape conv algorithm search happens at load, not on step 1 (it cost
~0.4 s on the first SD1.5 step). Dynamic H/W axes must never be resolved to 1 —
the UNet and encoder downsample and reject a 1x1 input. Without CUDA the two
spatial warmups are not run: a full-size forward on CPU costs a whole denoising
step. The VAE decoder is still warmed up at a 1x1 latent.