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
- mid (optional, LoCon)
- alpha (optional)

A layer is linear (`down` [rank, in], `up` [out, rank]) or a convolution. A LoCon's
k×k convolution comes in two forms, both applied:

| Form | down | mid | up |
|---|---|---|---|
| plain | [rank, in, k, k] | none | [out, rank, 1, 1] |
| three-part (LyCORIS "tucker") | [rank, in, 1, 1] | [rank, rank, k, k] | [out, rank, 1, 1] |

`alpha` is divided by `down`'s first dimension in both.

LoHa (`.hada_w1_a` ...) and LoKr (`.lokr_w1` ...) layers are another kind of maths and are
not applied. They are counted per component (`ParsedLora::unsupportedFor`) and the log
names them (`N LoHa UNet layer(s) not applied`); they are not "unmatched" layers.

---

# UNet block naming

Two namings exist for the same UNet layers:

```
diffusers:  lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q
LDM / SGM:  lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q
```

The exported UNet uses the diffusers names. `ldmUnetKeyToDiffusers()` translates the
LDM form (common in SDXL LoRAs). `i` is the block index, the next number the sub-module:

| LDM | diffusers |
|---|---|
| `input_blocks_{i}_1_` (attention) | `down_blocks_{(i-1)/3}_attentions_{(i-1)%3}_` |
| `middle_block_1_` | `mid_block_attentions_0_` |
| `output_blocks_{i}_1_` (attention) | `up_blocks_{i/3}_attentions_{i%3}_` |
| `input_blocks_{i}_0_` (resnet) | `down_blocks_{(i-1)/3}_resnets_{(i-1)%3}_` |
| `middle_block_0_`, `middle_block_2_` | `mid_block_resnets_0_`, `mid_block_resnets_1_` |
| `output_blocks_{i}_0_` | `up_blocks_{i/3}_resnets_{i%3}_` |
| `input_blocks_{3,6,9}_0_op` | `down_blocks_{(i-1)/3}_downsamplers_0_conv` |
| `output_blocks_{2,5,8}_{1 or 2}_conv` | `up_blocks_{i/3}_upsamplers_0_conv` |
| `input_blocks_0_0`, `out_2` | `conv_in`, `conv_out` |

Inside a resnet: `in_layers_2` → `conv1`, `out_layers_3` → `conv2`, `emb_layers_1` →
`time_emb_proj`, `skip_connection` → `conv_shortcut`.

In an attention block only `transformer_blocks_*`, `proj_in` and `proj_out` are
translated. Any other name is left as it is. Only the layer name is translated, not the
`.lora_down.weight` tail of the key.

The resnet and sampler rows have run in the domain tests only: the one LoCon file tried
so far (SD 1.5, `Warrior_Couture`) uses the diffusers names.
