#pragma once
#include <cstdint>
#include <string>
#include <vector>

// The encoded text of the last run, kept with the loaded model, and what a run
// does about its text. Headless: no ONNX Runtime here (domain_tests).
//
// The encoded text depends on the two prompts and on the loaded model (its
// text encoders with their LoRAs, the number of chunks its UNet takes). The
// model cache keeps one GenerationContext per model folder and LoRA set and a
// re-import clears it, so text kept in the context can only be asked for again
// with the model that encoded it: the two prompts are the whole key, with the
// texts of the regions when the run has a prompt per region
// (docs/10_pipeline/regional_prompt.md).

namespace sd {

// The encoded text of one region: the shape of the prompt's own.
struct RegionText {
    std::vector<float> embed;   // [1, seq_len, dim]
    std::vector<float> pool;    // SDXL pooled; empty on SD 1.5
};

struct KeptText {
    bool                 valid = false;
    std::string          prompt, negative;
    std::vector<float>   text_embed, uncond_embed;
    std::vector<int64_t> embed_shape;                          // [1, seq_len, dim]
    std::vector<float>   text_embeds_pool, uncond_embeds_pool; // SDXL pooled; empty on SD 1.5
    // A prompt per region: the texts the regions were encoded from (region::textOf),
    // in their order, and what they gave. Empty for a plain run.
    std::vector<std::string> regionTexts;
    std::vector<RegionText>  regions;

    // The same number of chunks is given to every text of a run, so the same
    // two prompts with other regions are not the same encoded text.
    bool matches(const std::string& p, const std::string& n,
                 const std::vector<std::string>& r = {}) const {
        return valid && prompt == p && negative == n && regionTexts == r;
    }
};

// The state of the loaded model and of the run, as far as the text goes.
struct TextStepState {
    bool encodersReleased = false;  // the text encoder sessions are null (an earlier run)
    bool sdxl             = false;
    bool encodersOnCard   = false;  // they take the card's memory (CUDA sessions)
    bool controlRuns      = false;  // this run loads a ControlNet
};

struct TextStep {
    // The kept text is this run's: nothing is encoded, no encoder is needed.
    bool reuse   = false;
    // The encoders were released and this run has a new text: they are loaded
    // again first (after the ControlNet of the earlier run is released, the two
    // do not fit on a 12 GB card together with the SDXL UNet).
    bool reload  = false;
    // The encoders leave the card once the text is there. SDXL only: they are
    // about 3.3 GB that the steps and the decode need (a 12 GB card is full
    // without that). Where they are not on the card (DirectML, CPU) they only
    // leave for a ControlNet, as before.
    bool release = false;
};

inline TextStep planTextStep(const KeptText& kept, const std::string& prompt,
                             const std::string& negative, const TextStepState& s,
                             const std::vector<std::string>& regionTexts = {}) {
    TextStep step;
    step.reuse   = kept.matches(prompt, negative, regionTexts);
    step.reload  = !step.reuse && s.encodersReleased;
    step.release = s.sdxl && (s.encodersOnCard || s.controlRuns);
    return step;
}

} // namespace sd
