#pragma once
// What the app knows about a family of models (SD 1.5, SDXL), in one table:
// its id in the files, its name on the screen, its sizes, its hires ceilings,
// its VAE factor, its memory, its preview. A rule that depends on the family
// reads its figures here; the pipeline's own branches (which sessions, which
// inputs) stay in src/sd. The one parse of a family id is fromId(), which
// refuses what it does not know: nothing falls back to SD 1.5.
// Below every other module (plain values, no include but the enum).
#include "../enum/enums.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

struct ModelFamily {
    ModelType   type;
    const char* id;     // in registry.json ("arch"), model.json, controlnet.json and a record ("type")
    const char* name;   // on the screen, in the messages and in the log

    // ── Sizes (the rules are imagesize's) ─────────────────────────────────────
    int       nativeSide;   // the side the family was trained at
    int       minSide;
    int       maxSide;
    long long maxPixels;    // a count of pixels, not a side: a wide image may be longer than a square one
    // The sizes offered by name: the same names in every family, at about the
    // number of pixels the family was trained at.
    struct Named {
        const char* name;
        int         w;
        int         h;
    };
    static constexpr int kNamedCount = 5;
    std::array<Named, kNamedCount> namedSizes;

    // ── The hires pass ────────────────────────────────────────────────────────
    // SDXL's second pass at most 1.5x and at most the pixels of 1536 x 1536, the
    // validated maximum where the fp16 UNet and VAE fit on a 12 GB card in
    // isolation. In the app the UNet's arena stays resident during the decode,
    // so 1536 px can still run out of memory there: the user is told and can
    // lower the scale. A memory-aware cap and a tiled decode are in the backlog
    // rather than a harder cap here, which would penalise larger cards.
    // SD 1.5 has no ceiling; its slider goes from 1.0 to 2.0.
    float     hiresScaleCeiling;   // 0 = none
    long long hiresMaxPixels;      // 0 = none
    float     hiresSliderEnd;      // the end of the scale slider when nothing lowers it
    // A second pass of more pixels than this was measured slow, or out of
    // memory, on a card of 12 GB or less (imagesize::hiresPassSlow). SDXL:
    // 1152 x 1152 (scale 1.125) ends; 1280 x 1280 and above ran out of memory.
    long long hiresSlowPixels;

    // The VAE's scaling factor when model.json gives none.
    float vaeScalingFactor;

    // Peak GPU memory of a generation, in MiB: rough figures from the 12 GB dev
    // card (2026-12-04), where ONNX Runtime keeps what it has taken. SDXL alone
    // was seen at 11.5 GB; SD 1.5 at about 5.5 GB at 512 px.
    std::int64_t modelMb;

    // The preview of a latent: red, green and blue as a weighted sum of the
    // four latent channels, plus a constant. The usual approximation of the VAE
    // decoder by one linear layer; the values are those the other Stable
    // Diffusion tools use for their own previews.
    float previewWeight[4][3];
    float previewBias[3];

    // A LoRA can be trained on a model of this family (the Train screen).
    bool trainable;
};

namespace modelfamily {

inline constexpr ModelFamily kSd15{
    ModelType::SD15, "sd15", "SD 1.5",
    512, 256, 1024, 1024LL * 1024,
    {{{"Square", 512, 512}, {"Portrait", 512, 768}, {"Landscape", 768, 512},
      {"Tall", 448, 768},   {"Wide", 768, 448}}},
    0.0f, 0, 2.0f, 768LL * 768,
    0.18215f,
    5500,
    {{0.3512f, 0.2297f, 0.3227f},
     {0.3250f, 0.4974f, 0.2350f},
     {-0.2829f, 0.1762f, 0.2721f},
     {-0.2120f, -0.2616f, -0.7177f}},
    {0.f, 0.f, 0.f},
    false,
};

inline constexpr ModelFamily kSdxl{
    ModelType::SDXL, "sdxl", "SDXL",
    1024, 512, 2048, 1536LL * 1024,
    {{{"Square", 1024, 1024}, {"Portrait", 832, 1216}, {"Landscape", 1216, 832},
      {"Tall", 768, 1344},    {"Wide", 1344, 768}}},
    1.5f, 1536LL * 1536, 1.5f, 1152LL * 1152,
    0.13025f,
    11500,
    {{0.3651f, 0.4232f, 0.4341f},
     {-0.2533f, -0.0042f, 0.1068f},
     {0.1076f, 0.1111f, -0.0362f},
     {-0.3165f, -0.2492f, -0.2188f}},
    {0.1084f, -0.0175f, -0.0011f},
    true,
};

// Every family, in the order of the enum.
inline constexpr std::array<const ModelFamily*, 2> kAll{&kSd15, &kSdxl};

constexpr const ModelFamily& of(ModelType type) {
    return type == ModelType::SDXL ? kSdxl : kSd15;
}

// The family of that id; nothing for any other text (another case, "", a
// family the app does not run).
constexpr std::optional<ModelType> fromId(std::string_view id) {
    for (const ModelFamily* family : kAll)
        if (id == family->id) return family->type;
    return std::nullopt;
}

} // namespace modelfamily
