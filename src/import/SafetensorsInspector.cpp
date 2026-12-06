#include "SafetensorsInspector.hpp"
#include "../sd/SafetensorsLimits.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>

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
        case Architecture::SD15: return "sd15";
        case Architecture::SDXL: return "sdxl";
        default:                 return "auto";
    }
}

// ── String-search heuristics ──────────────────────────────────────────────────

static size_t countSubstr(const std::string& hay, const char* needle) {
    size_t count = 0;
    size_t pos   = 0;
    const size_t len = strlen(needle);
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += len;
    }
    return count;
}

static bool contains(const std::string& hay, const char* needle) {
    return hay.find(needle) != std::string::npos;
}

// The width of the text a network reads: the second dimension of the first
// cross-attention weight (`...attn2.to_k.weight`, shape [channels, text width]).
// 0 when the header has no such tensor or its shape cannot be read. `needle`
// is the end of that tensor's name, closing quote included.
static long textWidth(const std::string& header, const char* needle = "attn2.to_k.weight\"") {
    const size_t key = header.find(needle);
    if (key == std::string::npos) return 0;
    const size_t end   = header.find('}', key);
    const size_t shape = header.find("\"shape\"", key);
    if (shape == std::string::npos || end == std::string::npos || shape > end) return 0;
    const size_t open  = header.find('[', shape);
    const size_t comma = header.find(',', open);
    const size_t close = header.find(']', open);
    if (open == std::string::npos || comma == std::string::npos
        || close == std::string::npos || comma > close || close > end) return 0;
    return std::strtol(header.c_str() + comma + 1, nullptr, 10);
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

    // ── Architecture ─────────────────────────────────────────────────────────
    if (contains(header, "conditioner.embedders.1."))
        info.architecture = SafetensorsInfo::Architecture::SDXL;
    else if (contains(header, "model.diffusion_model.") || contains(header, "cond_stage_model."))
        info.architecture = SafetensorsInfo::Architecture::SD15;

    // ── Model type ───────────────────────────────────────────────────────────
    const size_t loraUp   = countSubstr(header, "lora_up.weight");
    const size_t loraDown = countSubstr(header, "lora_down.weight");

    // Count total tensors by "data_offsets" entries
    info.tensorCount = static_cast<int>(countSubstr(header, "\"data_offsets\""));

    // The UNet's first convolution: every single-file checkpoint (SD 1.5 and
    // SDXL) has this exact key, no LoRA does. Checked before the LoRA rule: a
    // full model can carry LoRA keys next to its own weights (a merge tool left
    // 216 `lora_te_*` keys in one), and was refused as a LoRA.
    const bool hasFullUnet =
        contains(header, "\"model.diffusion_model.input_blocks.0.0.weight\"");

    // A ControlNet: the block that reads the control image, under the name of
    // the published single files or of a diffusers file. Tested first: the
    // first ControlNet files carry a whole model next to the ControlNet. Its
    // family is the width of the text it reads, as it has no text encoder.
    const bool isControlNet =
        contains(header, "\"control_model.input_hint_block.0.weight\"")
        || contains(header, "\"controlnet_cond_embedding.conv_in.weight\"");

    if (isControlNet) {
        info.modelType = SafetensorsInfo::ModelType::ControlNet;
        const long width = textWidth(header);
        info.architecture = width == 768  ? SafetensorsInfo::Architecture::SD15
                          : width == 2048 ? SafetensorsInfo::Architecture::SDXL
                          :                 SafetensorsInfo::Architecture::Unknown;
    } else if (hasFullUnet) {
        info.modelType = SafetensorsInfo::ModelType::Checkpoint;
    } else if (loraUp + loraDown >= 5) {
        info.modelType = SafetensorsInfo::ModelType::LoRA;
        // Its family, for the LoRA list of the window: the width of the text
        // its cross-attention layers read (the `down` weight is [rank, text
        // width]), else the names of the text encoders it changes.
        long width = textWidth(header, "attn2_to_k.lora_down.weight\"");
        if (width == 0) width = textWidth(header, "attn2.to_k.lora_down.weight\"");
        if (width == 768)
            info.architecture = SafetensorsInfo::Architecture::SD15;
        else if (width == 2048)
            info.architecture = SafetensorsInfo::Architecture::SDXL;
        else if (width == 0 && (contains(header, "\"lora_te2_") || contains(header, "\"lora_te1_")))
            info.architecture = SafetensorsInfo::Architecture::SDXL;
        else if (width == 0 && contains(header, "\"lora_te_"))
            info.architecture = SafetensorsInfo::Architecture::SD15;
        else
            info.architecture = SafetensorsInfo::Architecture::Unknown;
    } else if (info.architecture != SafetensorsInfo::Architecture::Unknown) {
        info.modelType = SafetensorsInfo::ModelType::Checkpoint;
    } else if (contains(header, "\"encoder.") && contains(header, "\"decoder.")) {
        // Standalone VAE: has encoder + decoder blocks but no diffusion model keys
        info.modelType = SafetensorsInfo::ModelType::VAE;
    }

    // ── Dominant dtype ───────────────────────────────────────────────────────
    const size_t nF16  = countSubstr(header, "\"F16\"");
    const size_t nF32  = countSubstr(header, "\"F32\"");
    const size_t nBF16 = countSubstr(header, "\"BF16\"");

    if (nF16 >= nF32 && nF16 >= nBF16)
        info.dtype = "F16";
    else if (nBF16 >= nF32)
        info.dtype = "BF16";
    else
        info.dtype = "F32";

    info.valid = true;
    return info;
}
