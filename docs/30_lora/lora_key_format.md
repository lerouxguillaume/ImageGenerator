# LoRA Key Format (Kohya)

LoRA keys follow naming patterns. The prefix names the component
(`LoraComponent`, `src/portraits/sd/LoraParser.cpp`):

| Prefix | Component |
|---|---|
| `lora_unet_` | UNet |
| `lora_te_` | text encoder (SD 1.5) |
| `lora_te1_` | text encoder 1 (SDXL, CLIP-L) |
| `lora_te2_` | text encoder 2 (SDXL, OpenCLIP-G) |

`parseLoraLayers()` keeps the layers of each component apart (`ParsedLora::textEncoder`,
`textEncoder2`, `unet`). With the prefix stripped, `text_model_encoder_layers_0_mlp_fc1`
exists in both text encoders, so the component cannot be recovered from the name.

---

# Structure

Each layer:
- down
- up
- alpha (optional)

---

# UNet block naming

Two namings exist for the same UNet layers:

```
diffusers:  lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q
LDM / SGM:  lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q
```

The exported UNet uses the diffusers names. `ldmUnetKeyToDiffusers()` translates the
LDM form (common in SDXL LoRAs) for attention blocks:

| LDM | diffusers |
|---|---|
| `input_blocks_{i}_1_` | `down_blocks_{(i-1)/3}_attentions_{(i-1)%3}_` |
| `middle_block_1_` | `mid_block_attentions_0_` |
| `output_blocks_{i}_1_` | `up_blocks_{i/3}_attentions_{i%3}_` |

Only `transformer_blocks_*`, `proj_in` and `proj_out` are translated. Resnet and
sampler layers (LoCon / 3×3 convolution LoRAs) are left as they are and do not match:
their base weights are not exported.
