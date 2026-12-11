#include "SafetensorsInspector.hpp"
#include "../family/ModelFamily.hpp"
#include "SafetensorsLimits.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>

// ── SafetensorsInfo helpers ───────────────────────────────────────────────────

const char* SafetensorsInfo::modelTypeName() const noexcept {
    switch (modelType) {
        case ModelType::Checkpoint: return "Checkpoint";
        case ModelType::LoRA:       return "LoRA";
        case ModelType::VAE:        return "VAE";
        case ModelType::ControlNet: return "ControlNet";
        default:                    return "Unknown";
    }
}

const char* SafetensorsInfo::architectureName() const noexcept {
    switch (architecture) {
        case Architecture::SD15: return "SD 1.5";
        case Architecture::SDXL: return "SDXL";
        default:                 return "Unknown";
    }
}

const char* SafetensorsInfo::archArg() const noexcept {
    switch (architecture) {
        case Architecture::SD15: return modelfamily::kSd15.id;
        case Architecture::SDXL: return modelfamily::kSdxl.id;
        default:                 return "auto";
    }
}

// ── Reading the header ────────────────────────────────────────────────────────
// The header is parsed, and every rule below looks at the names, shapes and
// dtypes of the tensors themselves. It used to be searched as text, where a
// `__metadata__` value could answer for a tensor: training tools write long
// metadata, sometimes with lists of key names in it.

static bool startsWith(const std::string& s, const char* prefix) {
    return s.rfind(prefix, 0) == 0;
}

static bool endsWith(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

static bool has(const std::string& s, const char* part) {
    return s.find(part) != std::string::npos;
}

// The second dimension of a tensor's shape: for a cross-attention `to_k`
// weight ([channels, text width]) or its LoRA `down` weight ([rank, text
// width]), the width of the text the network reads. 0 when it cannot be read.
static long secondDim(const nlohmann::ordered_json& tensor) {
    const auto shape = tensor.find("shape");
    if (shape == tensor.end() || !shape->is_array() || shape->size() < 2) return 0;
    const auto& d = (*shape)[1];
    return d.is_number_integer() ? static_cast<long>(d.get<long long>()) : 0;
}

// ── Inspector ────────────────────────────────────────────────────────────────

SafetensorsInfo SafetensorsInspector::inspect(const std::filesystem::path& path) {
    SafetensorsInfo info;

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        info.error = "Cannot open file: " + path.string();
        return info;
    }

    // Read 8-byte little-endian header size
    uint64_t headerSize = 0;
    f.read(reinterpret_cast<char*>(&headerSize), 8);
    if (!f || f.gcount() < 8) {
        info.error = "File too small to be a safetensors file";
        return info;
    }

    if (headerSize == 0 || headerSize > sd::kSafetensorsMaxHeaderBytes) {
        info.error = "Implausible header size (" + std::to_string(headerSize) + " bytes)";
        return info;
    }

    std::string header(static_cast<size_t>(headerSize), '\0');
    f.read(header.data(), static_cast<std::streamsize>(headerSize));
    if (static_cast<uint64_t>(f.gcount()) < headerSize) {
        info.error = "File truncated before end of header";
        return info;
    }

    // Parsed keeping the file's order: "the first cross-attention weight" below
    // is the first one of the file.
    const nlohmann::ordered_json doc = nlohmann::ordered_json::parse(header, nullptr, false);
    if (!doc.is_object()) {
        info.error = "The header is not a JSON object";
        return info;
    }

    // One pass over the tensors; `__metadata__` is not one.
    bool   sdxlKey = false, sd15Key = false;       // names of a whole model's parts
    bool   hasFullUnet = false, isControlNet = false;
    bool   te12Lora = false, teLora = false;       // LoRA keys of the text encoders
    bool   vaeEncoder = false, vaeDecoder = false;
    size_t loraLayers = 0;                         // `up` and `down` weights
    size_t nF16 = 0, nF32 = 0, nBF16 = 0;
    // Text widths, each from the first tensor of its kind (-1: none met yet).
    long   modelWidth = -1, loraWidth = -1;

    for (const auto& [name, tensor] : doc.items()) {
        if (name == "__metadata__" || !tensor.is_object()) continue;
        ++info.tensorCount;

        if (const auto dt = tensor.find("dtype"); dt != tensor.end() && dt->is_string()) {
            const std::string& d = dt->get_ref<const std::string&>();
            if (d == "F16") ++nF16; else if (d == "F32") ++nF32; else if (d == "BF16") ++nBF16;
        }

        if (has(name, "conditioner.embedders.1.")) sdxlKey = true;
        if (has(name, "model.diffusion_model.") || has(name, "cond_stage_model.")) sd15Key = true;

        // The UNet's first convolution: every single-file checkpoint (SD 1.5 and
        // SDXL) has this exact key, no LoRA does.
        if (name == "model.diffusion_model.input_blocks.0.0.weight") hasFullUnet = true;
        // A ControlNet: the block that reads the control image, under the name of
        // the published single files or of a diffusers file.
        if (name == "control_model.input_hint_block.0.weight"
            || name == "controlnet_cond_embedding.conv_in.weight") isControlNet = true;

        if (has(name, "lora_up.weight") || has(name, "lora_down.weight")) ++loraLayers;
        if (startsWith(name, "lora_te2_") || startsWith(name, "lora_te1_")) te12Lora = true;
        if (startsWith(name, "lora_te_")) teLora = true;
        if (startsWith(name, "encoder.")) vaeEncoder = true;
        if (startsWith(name, "decoder.")) vaeDecoder = true;

        if (modelWidth < 0 && endsWith(name, "attn2.to_k.weight")) modelWidth = secondDim(tensor);
        if (loraWidth < 0 && (endsWith(name, "attn2_to_k.lora_down.weight")
                              || endsWith(name, "attn2.to_k.lora_down.weight")))
            loraWidth = secondDim(tensor);
    }
    const auto family = [](long width) {
        return width == 768  ? SafetensorsInfo::Architecture::SD15
             : width == 2048 ? SafetensorsInfo::Architecture::SDXL
             :                 SafetensorsInfo::Architecture::Unknown;
    };

    // ── Architecture ─────────────────────────────────────────────────────────
    if (sdxlKey)
        info.architecture = SafetensorsInfo::Architecture::SDXL;
    else if (sd15Key)
        info.architecture = SafetensorsInfo::Architecture::SD15;

    // ── Model type ───────────────────────────────────────────────────────────
    if (isControlNet) {
        // Tested first: the first ControlNet files carry a whole model next to
        // the ControlNet. Its family is the width of the text it reads, as it
        // has no text encoder.
        info.modelType    = SafetensorsInfo::ModelType::ControlNet;
        info.architecture = family(modelWidth);
    } else if (hasFullUnet) {   // NOLINT(bugprone-branch-clone): a checkpoint again further down, the order is the rule
        // Before the LoRA rule: a full model can carry LoRA keys next to its
        // own weights (a merge tool left 216 `lora_te_*` keys in one), and was
        // refused as a LoRA.
        info.modelType = SafetensorsInfo::ModelType::Checkpoint;
    } else if (loraLayers >= 5) {
        info.modelType = SafetensorsInfo::ModelType::LoRA;
        // Its family, for the LoRA list of the window: the width of the text
        // its cross-attention layers read (the `down` weight is [rank, text
        // width]), else the names of the text encoders it changes.
        const long width = loraWidth < 0 ? 0 : loraWidth;
        if (width == 768 || width == 2048)
            info.architecture = family(width);
        else if (width == 0 && te12Lora)
            info.architecture = SafetensorsInfo::Architecture::SDXL;
        else if (width == 0 && teLora)
            info.architecture = SafetensorsInfo::Architecture::SD15;
        else
            info.architecture = SafetensorsInfo::Architecture::Unknown;
    } else if (info.architecture != SafetensorsInfo::Architecture::Unknown) {
        info.modelType = SafetensorsInfo::ModelType::Checkpoint;
    } else if (vaeEncoder && vaeDecoder) {
        // Standalone VAE: has encoder + decoder blocks but no diffusion model keys
        info.modelType = SafetensorsInfo::ModelType::VAE;
    }

    // ── Dominant dtype ───────────────────────────────────────────────────────
    if (nF16 >= nF32 && nF16 >= nBF16)
        info.dtype = "F16";
    else if (nBF16 >= nF32)
        info.dtype = "BF16";
    else
        info.dtype = "F32";

    info.valid = true;
    return info;
}
