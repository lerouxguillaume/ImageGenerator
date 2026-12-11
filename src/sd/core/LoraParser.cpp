// parseLoraLayers: groups safetensors keys into (down, mid, up, alpha) layers.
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

// A resnet layer: LDM name of the sub-layer -> diffusers name.
static const char* resnetLayer(const std::string& tail) {
    if (tail == "in_layers_2")     return "conv1";
    if (tail == "emb_layers_1")    return "time_emb_proj";
    if (tail == "out_layers_3")    return "conv2";
    if (tail == "skip_connection") return "conv_shortcut";
    return nullptr;
}

std::string ldmUnetKeyToDiffusers(const std::string& body) {
    // In an input / output block, sub-module 0 is the resnet and 1 the
    // attention. Both SD 1.5 and SDXL have 2 resnets per down block and 3 per up
    // block, so three consecutive LDM blocks make one diffusers block; the
    // third input block of a group is the downsampler (sub-module 0, "op"), and
    // the upsampler is the last sub-module of the third output block (1 when
    // the block has no attention, else 2).
    const auto block = [&](const char* side, int blk, const char* kind, int layer,
                           const std::string& tail) {
        return std::string(side) + "_blocks_" + std::to_string(blk) + "_" + kind + "_"
               + std::to_string(layer) + "_" + tail;
    };

    if (body == "input_blocks_0_0") return "conv_in";
    if (body == "out_2")            return "conv_out";

    size_t pos = 0;
    int    i   = 0;
    int    sub = 0;
    if (startsWithAt(body, 0, "input_blocks_")) {
        pos = 13;
        if (!readIndex(body, pos, i) || !readIndex(body, pos, sub)) return body;
        const std::string tail = body.substr(pos);
        if (i == 0) return body;
        const int blk = (i - 1) / 3, layer = (i - 1) % 3;
        if (sub == 1) {
            if (layer == 2 || !isAttentionTail(body, pos)) return body;
            return block("down", blk, "attentions", layer, tail);
        }
        if (sub != 0) return body;
        if (layer == 2)
            return tail == "op" ? block("down", blk, "downsamplers", 0, "conv") : body;
        const char* name = resnetLayer(tail);
        return name ? block("down", blk, "resnets", layer, name) : body;
    }
    if (startsWithAt(body, 0, "output_blocks_")) {
        pos = 14;
        if (!readIndex(body, pos, i) || !readIndex(body, pos, sub)) return body;
        const std::string tail = body.substr(pos);
        if (sub == 0) {
            const char* name = resnetLayer(tail);
            return name ? block("up", i / 3, "resnets", i % 3, name) : body;
        }
        if (sub == 1 && isAttentionTail(body, pos))
            return block("up", i / 3, "attentions", i % 3, tail);
        if ((sub == 1 || sub == 2) && i % 3 == 2 && tail == "conv")
            return block("up", i / 3, "upsamplers", 0, "conv");
        return body;
    }
    if (startsWithAt(body, 0, "middle_block_")) {
        pos = 13;
        if (!readIndex(body, pos, sub)) return body;
        const std::string tail = body.substr(pos);
        if (sub == 1)
            return isAttentionTail(body, pos) ? "mid_block_attentions_0_" + tail : body;
        if (sub != 0 && sub != 2) return body;
        const char* name = resnetLayer(tail);
        return name ? "mid_block_resnets_" + std::to_string(sub / 2) + "_" + name : body;
    }
    return body;
}

// The adapter types whose layers are not applied, by the tensor name that
// marks one layer of them.
static const char* unsupportedType(const std::string& body, size_t& baseLen) {
    static const struct { const char* suffix; const char* type; } kMarkers[] = {
        {".hada_w1_a", "LoHa"},
        {".lokr_w1", "LoKr"}, {".lokr_w1_a", "LoKr"},
    };
    for (const auto& m : kMarkers)
        if (endsWith(body, m.suffix)) {
            baseLen = body.size() - std::char_traits<char>::length(m.suffix);
            return m.type;
        }
    return nullptr;
}

std::optional<LoraComponent> loraKeyComponent(const std::string& key, size_t* prefixLen) {
    // lora_unet_  → UNet layers
    // lora_te_    → text encoder (SD 1.5)
    // lora_te1_   → text encoder 1 (SDXL, CLIP-L)
    // lora_te2_   → text encoder 2 (SDXL, OpenCLIP-G)
    static const struct { const char* prefix; LoraComponent component; } kPrefixes[] = {
        {"lora_unet_", LoraComponent::Unet},
        {"lora_te2_", LoraComponent::TextEncoder2},
        {"lora_te1_", LoraComponent::TextEncoder},
        {"lora_te_", LoraComponent::TextEncoder},
    };
    for (const auto& p : kPrefixes)
        if (key.rfind(p.prefix, 0) == 0) {
            if (prefixLen) *prefixLen = std::char_traits<char>::length(p.prefix);
            return p.component;
        }
    return std::nullopt;
}

ParsedLora parseLoraLayers(const SafetensorsMap& lora) {
    ParsedLora result;

    for (const auto& [key, tensor] : lora) {
        std::string              body;
        ParsedLora::Layers*      layers      = nullptr;
        ParsedLora::Unsupported* unsupported = nullptr;
        size_t                   prefix      = 0;
        const std::optional<LoraComponent> component = loraKeyComponent(key, &prefix);
        if (!component) continue;
        switch (*component) {
            case LoraComponent::Unet: {
                // Translate the layer name only, not the ".lora_down.weight" tail.
                const size_t dot = key.find('.', prefix);
                body = ldmUnetKeyToDiffusers(
                    key.substr(prefix, dot == std::string::npos ? dot : dot - prefix));
                if (dot != std::string::npos) body += key.substr(dot);
                layers      = &result.unet;
                unsupported = &result.unsupportedUnet;
                break;
            }
            case LoraComponent::TextEncoder2:
                body        = key.substr(prefix);
                layers      = &result.textEncoder2;
                unsupported = &result.unsupportedTextEncoder2;
                break;
            case LoraComponent::TextEncoder:
                body        = key.substr(prefix);
                layers      = &result.textEncoder;
                unsupported = &result.unsupportedTextEncoder;
                break;
        }

        size_t baseLen = 0;
        if (const char* type = unsupportedType(body, baseLen)) {
            ++(*unsupported)[type];
            continue;
        }

        if (endsWith(body, ".lora_down.weight"))
            (*layers)[body.substr(0, body.size() - 17)].down = &tensor;
        else if (endsWith(body, ".lora_mid.weight"))
            (*layers)[body.substr(0, body.size() - 16)].mid = &tensor;
        else if (endsWith(body, ".lora_up.weight"))
            (*layers)[body.substr(0, body.size() - 15)].up = &tensor;
        else if (endsWith(body, ".alpha") && !tensor.data.empty())
            (*layers)[body.substr(0, body.size() - 6)].alpha = tensor.data[0];
    }

    return result;
}

} // namespace sd
