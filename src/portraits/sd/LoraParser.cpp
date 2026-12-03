// parseLoraLayers: groups safetensors keys into (down, up, alpha) triplets.
#include "SdOnnxPatcher.hpp"

namespace sd {

static bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static bool startsWithAt(const std::string& s, size_t pos, const char* prefix) {
    return s.compare(pos, std::char_traits<char>::length(prefix), prefix) == 0;
}

// Reads "<digits>_" at pos. On success pos is moved past the '_'.
static bool readIndex(const std::string& s, size_t& pos, int& out) {
    size_t p = pos;
    int    v = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9' && p - pos < 4)
        v = v * 10 + (s[p++] - '0');
    if (p == pos || p >= s.size() || s[p] != '_') return false;
    out = v;
    pos = p + 1;
    return true;
}

// The part of an attention block a LoRA can target.
static bool isAttentionTail(const std::string& s, size_t pos) {
    return startsWithAt(s, pos, "transformer_blocks_")
        || startsWithAt(s, pos, "proj_in")
        || startsWithAt(s, pos, "proj_out");
}

std::string ldmUnetKeyToDiffusers(const std::string& body) {
    // In an input / output block, sub-module 1 is the attention (0 is the
    // resnet). Both SD 1.5 and SDXL have 2 resnets per down block and 3 per up
    // block, so three consecutive LDM blocks make one diffusers block; the
    // third input block of a group is the downsampler and has no attention.
    const auto attention = [&](size_t pos, const char* side, int block, int layer) {
        return std::string(side) + "_blocks_" + std::to_string(block) + "_attentions_"
               + std::to_string(layer) + "_" + body.substr(pos);
    };

    size_t pos = 0;
    int    i   = 0;
    if (startsWithAt(body, 0, "input_blocks_")) {
        pos = 13;
        if (!readIndex(body, pos, i) || !startsWithAt(body, pos, "1_")) return body;
        pos += 2;
        if (i < 1 || (i - 1) % 3 == 2 || !isAttentionTail(body, pos)) return body;
        return attention(pos, "down", (i - 1) / 3, (i - 1) % 3);
    }
    if (startsWithAt(body, 0, "output_blocks_")) {
        pos = 14;
        if (!readIndex(body, pos, i) || !startsWithAt(body, pos, "1_")) return body;
        pos += 2;
        if (!isAttentionTail(body, pos)) return body;
        return attention(pos, "up", i / 3, i % 3);
    }
    if (startsWithAt(body, 0, "middle_block_1_")) {
        pos = 15;
        if (!isAttentionTail(body, pos)) return body;
        return "mid_block_attentions_0_" + body.substr(pos);
    }
    return body;
}

ParsedLora parseLoraLayers(const SafetensorsMap& lora) {
    ParsedLora result;

    for (const auto& [key, tensor] : lora) {
        std::string        body;
        ParsedLora::Layers* layers = nullptr;
        // Strip known kohya LoRA prefixes.
        // lora_unet_  → UNet layers
        // lora_te_    → text encoder (SD 1.5)
        // lora_te1_   → text encoder 1 (SDXL, CLIP-L)
        // lora_te2_   → text encoder 2 (SDXL, OpenCLIP-G)
        if (key.rfind("lora_unet_", 0) == 0) {
            body   = ldmUnetKeyToDiffusers(key.substr(10));
            layers = &result.unet;
        } else if (key.rfind("lora_te2_", 0) == 0) {
            body   = key.substr(9);
            layers = &result.textEncoder2;
        } else if (key.rfind("lora_te1_", 0) == 0) {
            body   = key.substr(9);
            layers = &result.textEncoder;
        } else if (key.rfind("lora_te_", 0) == 0) {
            body   = key.substr(8);
            layers = &result.textEncoder;
        } else {
            continue;
        }

        if (endsWith(body, ".lora_down.weight"))
            (*layers)[body.substr(0, body.size() - 17)].down = &tensor;
        else if (endsWith(body, ".lora_up.weight"))
            (*layers)[body.substr(0, body.size() - 15)].up = &tensor;
        else if (endsWith(body, ".alpha") && !tensor.data.empty())
            (*layers)[body.substr(0, body.size() - 6)].alpha = tensor.data[0];
    }

    return result;
}

} // namespace sd
