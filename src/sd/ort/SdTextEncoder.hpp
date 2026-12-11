#pragma once
#include "SdTypes.hpp"
#include "../../prompt/ClipTokenizer.hpp"
#include "../../prompt/PromptChunks.hpp"
#include <vector>
#include <string>

namespace sd {

// The prompt is given as its chunks (prompt_chunks::plan): each chunk of 77
// tokens goes through the encoder on its own and the hidden states are put end
// to end, so the result is (1, 77 x chunks, dim). One chunk is the prompt as
// it was always encoded. `prompt` is only written in the log.

// SD 1.5: single CLIP-L encoder → fp32 embedding + shape.
std::vector<float> encodeText(const prompt_chunks::Plan& plan,
                              const std::string& prompt,
                              GenerationContext& ctx,
                              std::vector<int64_t>& out_shape);

// SDXL: CLIP-L + OpenCLIP-G, hidden states concatenated → (1, 77 x chunks, 2048).
// out_pooled receives the pooled output of encoder 2 for the first chunk: (1, 1280).
std::vector<float> encodeTextSDXL(const prompt_chunks::Plan& plan,
                                  const std::string& prompt,
                                  GenerationContext& ctx,
                                  std::vector<int64_t>& out_shape,
                                  std::vector<float>& out_pooled);

// The two prompts cut for this model (three chunks at most when the UNet takes
// a text of any length, one otherwise) and given the same number of chunks:
// the UNet step uses one text shape for both. Logs what is cut off.
// `regionTexts`: the texts of a run with a prompt per region (region::textOf),
// cut the same way and given that same number of chunks.
struct PromptPlans {
    prompt_chunks::Plan              positive, negative;
    std::vector<prompt_chunks::Plan> regions;
};
PromptPlans planPrompts(const ClipTokenizer& tokenizer, const std::string& prompt,
                        const std::string& negative, const GenerationContext& ctx,
                        const std::vector<std::string>& regionTexts = {});

// Both prompts, and the texts of the regions, encoded into `cond`.
void encodePrompts(const std::string& prompt, const std::string& neg_prompt,
                   const std::vector<std::string>& regionTexts,
                   const ModelConfig& cfg, GenerationContext& ctx, Conditioning& cond);

// The encoded text of a run, kept with the loaded model and taken back by a
// run with the same two prompts (TextReuse.hpp). Copies: a few MB at most.
void keepText(KeptText& kept, const std::string& prompt, const std::string& neg_prompt,
              const std::vector<std::string>& regionTexts, const Conditioning& cond);
void takeKeptText(const KeptText& kept, Conditioning& cond);

// The log lines on the two encoded prompts (near-identical ones mean the
// guidance does nothing). `condPath`: the debug dump of what the UNet is given
// for the text (DebugDumps::condPath); empty = none.
void logEmbeddingStats(const Conditioning& cond, const std::string& condPath);

} // namespace sd
