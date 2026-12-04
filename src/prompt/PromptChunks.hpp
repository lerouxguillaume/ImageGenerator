#pragma once
#include "Prompt.hpp"
#include "../enum/enums.hpp"
#include <cstdint>
#include <string>
#include <vector>

class ClipTokenizer;

// A prompt longer than CLIP reads at once (75 tokens) is cut into chunks; each
// chunk goes through the text encoder on its own and the results are put end
// to end for the UNet. This is the cutting, free of ONNX Runtime and covered
// by the domain tests. docs/10_pipeline/pipeline_orchestration.md
namespace prompt_chunks {

inline constexpr int kChunkTokens = 75;   // content tokens of a chunk (77 with begin and end)
inline constexpr int kChunkLength = 77;
// The longest text length the UNets were run with (2026-12-04): 3 x 77.
inline constexpr int kMaxChunks   = 3;
// A cut prefers the last comma among this many tokens before the limit.
inline constexpr int kCommaLookBack = 20;

struct Chunk {
    std::vector<std::int64_t> ids;       // kChunkLength: begin, content, end-of-text padding
    std::vector<float>        weights;   // kChunkLength: 1 on begin / end / padding
};

struct Plan {
    std::vector<Chunk> chunks;     // at least one, at most `maxChunks`
    int  tokens   = 0;             // content tokens of the whole prompt
    int  dropped  = 0;             // of which not in any chunk (past the last one)
    bool weighted = false;         // some token has a weight other than 1
};

// Cuts `prompt` (a compiled prompt string: weights as "(text:1.3)", <tags>
// removed here) into chunks.
//  - The word BREAK, in capitals, ends a chunk: what follows starts a new one.
//  - A part longer than a chunk is cut after the last comma found in the
//    kCommaLookBack tokens before the limit, else at the limit.
//  - With maxChunks == 1 (a UNet that takes 77 tokens only) BREAK is dropped
//    and the text is cut at the limit, as before chunks existed.
// A prompt that fits in one chunk gives the ids and weights it always gave.
Plan plan(const ClipTokenizer& tokenizer, const std::string& prompt, int maxChunks = kMaxChunks);

// A chunk with no content, to give two prompts the same number of chunks.
Chunk emptyChunk();
void  padTo(Plan& p, std::size_t chunks);

// The compiled positive string of a prompt written in blocks, with BREAK put
// between blocks so that a block is not cut where whole blocks fit: blocks are
// packed in order into chunks, and `extra` (the model's quality boosters, may
// be empty) goes after the last block. The same string as
// PromptCompiler::compile gives when everything fits in one chunk, or when `p`
// is not in blocks.
std::string compileBlocks(const ClipTokenizer& tokenizer, const Prompt& p,
                          const std::vector<Token>& extra, ModelType model);

} // namespace prompt_chunks
