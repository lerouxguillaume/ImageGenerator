#pragma once
// Declared here, defined in:
//   OnnxParser.cpp       — resolveBundle + parseExternalIndex (protobuf parsing)
//   OnnxIndex.cpp        — buildExternalSuffixIndex (O(1) suffix lookup table)
//   LoraParser.cpp       — parseLoraLayers (kohya key grouping)
//   LoraMath.cpp         — computeLoraDelta (matmul + scale)
//   LoraInjector.cpp     — LoraInjector: companion weights + delta computation + merged-tensor cache
//   SdLoraMatch.hpp/.cpp — matchExternalLoraKey (suffix-index lookup + ambiguity detection)
#include "../../failure/Failure.hpp"
#include "SdSafetensors.hpp"
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {

// ── Model bundle ──────────────────────────────────────────────────────────────
// Treats an ONNX model as a single atomic unit: the graph file (.onnx) and its
// optional external-data companion (.onnx.data).

struct OnnxModelBundle {
    std::filesystem::path onnxPath;  // always present
    std::filesystem::path dataPath;  // empty iff there is no .onnx.data companion

    bool hasExternalData() const noexcept { return !dataPath.empty(); }
};

// Probes the filesystem to detect the model layout.
// Sets dataPath = onnxPath + ".data" when that companion file exists.
// An Input failure if onnxPath itself does not exist.
failure::Result<OnnxModelBundle> resolveBundle(const std::filesystem::path& onnxPath);

// ── External-data tensor index ────────────────────────────────────────────────
// Parsed once per .onnx file; used by the AddExternalInitializers LoRA path.

struct ExternalTensorMeta {
    std::string          onnxName;    // exact initializer name as stored in the ONNX graph
    std::vector<int64_t> shape;
    int32_t              dtype       = 0;   // 1=float32, 10=float16
    // Where the values are: a file next to the .onnx, and the byte range in it.
    std::string          location;
    int64_t              offset      = 0;
    int64_t              length      = 0;
};

// Key: normalised ONNX initializer name (dots/slashes → '_') for LoRA key matching.
using OnnxExternalIndex   = std::map<std::string, ExternalTensorMeta>;
using OnnxExternalIndexIt = OnnxExternalIndex::const_iterator;

struct ExternalSuffixEntry {
    OnnxExternalIndexIt it;
    size_t              suffixLen;
};
using OnnxExternalSuffixIndex = std::unordered_map<std::string, std::vector<ExternalSuffixEntry>>;

// Parses the .onnx file and returns metadata for all external-data initializers.
// Returns an empty map for a fully-inline model.
// An Input failure, naming the file, when it cannot be read or is not an ONNX
// model's.
failure::Result<OnnxExternalIndex> parseExternalIndex(const OnnxModelBundle& bundle);

// Reads one external initializer's values from the data file in `onnxDir`, as
// float32. False (with `out` untouched) when the file is missing or short, the
// dtype is not float16 / float32, or the byte length does not match the shape.
bool readExternalTensor(const std::filesystem::path& onnxDir,
                        const ExternalTensorMeta&    meta,
                        std::vector<float>&          out);

// Builds a suffix lookup table over an OnnxExternalIndex.
// Enables O(1) LoRA key matching by suffix. The returned map holds iterators
// into `index`; `index` must outlive it.
OnnxExternalSuffixIndex buildExternalSuffixIndex(const OnnxExternalIndex& index);

// ── LoRA layer types ──────────────────────────────────────────────────────────

// One LoRA layer entry: down, up, optional mid, and optional alpha scalar.
// `mid` is the LoCon form of a k×k convolution in three parts (LyCORIS
// "tucker"): down [r, in, 1, 1], mid [r, r, k, k], up [out, r, 1, 1]. The
// plain form keeps the kernel in down ([r, in, k, k]) and has no mid.
struct LoraLayer {
    const SafeTensor* down  = nullptr;
    const SafeTensor* mid   = nullptr;
    const SafeTensor* up    = nullptr;
    float             alpha = 0.0f;  // 0 → default to rank
};

// The model component a LoRA layer patches, read from the kohya key prefix.
enum class LoraComponent { TextEncoder, TextEncoder2, Unet };

// Result of grouping a SafetensorsMap into (down, up, alpha) triplets, per
// component. A layer is only ever matched against its own component's model:
// with the prefix stripped, "text_model_encoder_layers_0_mlp_fc1" exists in both
// text encoders.
struct ParsedLora {
    using Layers = std::map<std::string, LoraLayer>;  // key = base layer name (prefix stripped)
    Layers textEncoder;    // lora_te_  (SD 1.5), lora_te1_ (SDXL, CLIP-L)
    Layers textEncoder2;   // lora_te2_ (SDXL, OpenCLIP-G)
    Layers unet;           // lora_unet_

    // Layers of an adapter type that is not applied, per component: type name
    // ("LoHa", "LoKr") -> number of layers. They are in none of the maps above.
    using Unsupported = std::map<std::string, int>;
    Unsupported unsupportedTextEncoder, unsupportedTextEncoder2, unsupportedUnet;

    const Layers& layersFor(LoraComponent c) const {
        switch (c) {
            case LoraComponent::TextEncoder:  return textEncoder;
            case LoraComponent::TextEncoder2: return textEncoder2;
            default:                          return unet;
        }
    }
    const Unsupported& unsupportedFor(LoraComponent c) const {
        switch (c) {
            case LoraComponent::TextEncoder:  return unsupportedTextEncoder;
            case LoraComponent::TextEncoder2: return unsupportedTextEncoder2;
            default:                          return unsupportedUnet;
        }
    }
};

// The component a LoRA file's tensor belongs to, by its kohya prefix
// (lora_unet_, lora_te_, lora_te1_, lora_te2_); nullopt for any other name.
// `prefixLen`, when given, receives the length of that prefix. A loader reads
// only its component's tensors of the file with it.
std::optional<LoraComponent> loraKeyComponent(const std::string& key,
                                              size_t* prefixLen = nullptr);

// Groups safetensors keys from `lora` into ParsedLora by stripping the kohya
// prefix (lora_unet_, lora_te_, lora_te1_, lora_te2_) and suffixes
// (.lora_down.weight, etc.). UNet names go through ldmUnetKeyToDiffusers().
ParsedLora parseLoraLayers(const SafetensorsMap& lora);

// UNet layer name in the original (LDM / SGM) block naming -> the diffusers
// naming the exported UNet uses. Many SDXL LoRAs are written that way:
//   input_blocks_4_1_transformer_blocks_0_attn1_to_q
//     -> down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q
//   middle_block_1_...   -> mid_block_attentions_0_...
//   output_blocks_3_1_... -> up_blocks_1_attentions_0_...
// and the layers a LoCon adds:
//   input_blocks_4_0_in_layers_2   -> down_blocks_1_resnets_0_conv1
//   input_blocks_3_0_op            -> down_blocks_0_downsamplers_0_conv
//   output_blocks_2_1_conv         -> up_blocks_0_upsamplers_0_conv
// A name that is not one of these forms is returned unchanged.
std::string ldmUnetKeyToDiffusers(const std::string& body);

// Computes delta = effectiveScale * (lora_up @ lora_down), entirely in fp32.
// lora_up:   [out_feat, rank]
// lora_down: [rank, in_feat]
// Returns a flat [out_feat * in_feat] vector.
std::vector<float> computeLoraDelta(const SafeTensor& up,
                                    const SafeTensor& down,
                                    float             effectiveScale);

// What a layer's weight change looks like, read from its tensors' shapes.
// `ok` is false when the shapes do not fit together (untrusted file); `error`
// then says why.
struct LoraDeltaDims {
    bool        ok      = false;
    int64_t     rank    = 0;   // down.shape[0]: what alpha is divided by
    int64_t     outFeat = 0;
    int64_t     inFeat  = 0;   // elements per output row: in, or in * kH * kW
    std::string error;
};
LoraDeltaDims loraDeltaDims(const LoraLayer& layer);

// The weight change of one layer, flat [outFeat * inFeat], in the layout of the
// base weight ([out, in] or [out, in, kH, kW]). Handles the three-part
// convolution: delta[o,i,y,x] = scale * sum(up[o,a] * mid[a,b,y,x] * down[b,i]).
// Only call it when loraDeltaDims(layer).ok.
std::vector<float> computeLoraDelta(const LoraLayer& layer, float effectiveScale);

} // namespace sd
