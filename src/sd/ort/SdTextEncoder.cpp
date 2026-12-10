#include "SdTextEncoder.hpp"
#include "SdTiming.hpp"
#include "../../managers/Logger.hpp"

#include <algorithm>
#include <cmath>

namespace sd {

// Helper: copy ORT output tensor (fp16 or fp32) into a float32 vector.
static std::vector<float> tensorToFloat(Ort::Value& tensor) {
    auto info = tensor.GetTensorTypeAndShapeInfo();
    size_t n  = info.GetElementCount();
    std::vector<float> out(n);
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto* p = tensor.GetTensorData<Ort::Float16_t>();
        for (size_t k = 0; k < n; ++k) out[k] = static_cast<float>(p[k]);
    } else {
        const auto* p = tensor.GetTensorData<float>();
        std::copy(p, p + n, out.begin());
    }
    return out;
}

// The cutting into chunks and the weight of each token (tag stripping, A1111
// weight groups) live in prompt/PromptChunks.{hpp,cpp} and
// prompt/WeightedPrompt.{hpp,cpp}, covered by the headless domain tests.
using prompt_chunks::Chunk;
using prompt_chunks::Plan;
using prompt_chunks::kChunkLength;

// Scale hidden states in-place: embedding[seq * dim + d] *= weight[seq].
static void applyTokenWeights(std::vector<float>& embedding,
                               const std::vector<float>& weights,
                               int seq_len, int dim) {
    int weighted_count = 0;
    for (int s = 0; s < seq_len; ++s) {
        if (std::abs(weights[s] - 1.0f) < 1e-4f) continue;
        ++weighted_count;
        for (int d = 0; d < dim; ++d)
            embedding[s * dim + d] *= weights[s];
    }
    Logger::info("  token weights applied to " + std::to_string(weighted_count) + " position(s)");
}

static bool chunkWeighted(const Chunk& c) {
    return std::any_of(c.weights.begin(), c.weights.end(),
                       [](float w) { return std::abs(w - 1.0f) >= 1e-4f; });
}

static std::string chunkLabel(const Plan& plan, std::size_t i) {
    return plan.chunks.size() > 1
        ? "  chunk " + std::to_string(i + 1) + "/" + std::to_string(plan.chunks.size())
        : std::string{};
}

PromptPlans planPrompts(const ClipTokenizer& tokenizer, const std::string& prompt,
                        const std::string& negative, const GenerationContext& ctx,
                        const std::vector<std::string>& regionTexts) {
    const int maxChunks = ctx.unetTextLengthFree ? prompt_chunks::kMaxChunks : 1;
    PromptPlans plans{prompt_chunks::plan(tokenizer, prompt, maxChunks),
                      prompt_chunks::plan(tokenizer, negative, maxChunks), {}};
    for (const std::string& text : regionTexts)
        plans.regions.push_back(prompt_chunks::plan(tokenizer, text, maxChunks));
    const auto report = [&](const char* which, const Plan& p) {
        if (p.dropped > 0)
            // One chunk: CLIP reads 75 tokens (77 with begin and end) and a longer
            // prompt is cut there without any other sign.
            Logger::info(std::string(which) + " is " + std::to_string(p.tokens) + " tokens: "
                         + (maxChunks == 1 ? "CLIP reads " + std::to_string(prompt_chunks::kChunkTokens)
                                           : std::to_string(p.chunks.size()) + " chunks are read")
                         + ", the last " + std::to_string(p.dropped) + " are ignored");
        else if (p.chunks.size() > 1)
            Logger::info(std::string(which) + " is " + std::to_string(p.tokens) + " tokens: "
                         + std::to_string(p.chunks.size()) + " chunks");
    };
    report("Prompt", plans.positive);
    report("Negative prompt", plans.negative);
    std::size_t n = std::max(plans.positive.chunks.size(), plans.negative.chunks.size());
    for (std::size_t i = 0; i < plans.regions.size(); ++i) {
        report(("Region " + std::to_string(i + 1)).c_str(), plans.regions[i]);
        n = std::max(n, plans.regions[i].chunks.size());
    }
    prompt_chunks::padTo(plans.positive, n);
    prompt_chunks::padTo(plans.negative, n);
    for (prompt_chunks::Plan& r : plans.regions) prompt_chunks::padTo(r, n);
    return plans;
}

// ── SD 1.5 single-encoder ─────────────────────────────────────────────────────

// One chunk through CLIP-L → (77, dim) hidden states, weights applied.
static std::vector<float> encodeChunk(const Chunk& chunk, GenerationContext& ctx, int& dim) {
    std::vector<int64_t> token_ids = chunk.ids;
    auto tEnc = Clock::now();
    std::vector<int64_t> token_shape = {1, kChunkLength};

    std::vector<Ort::Value> te_inputs;
    te_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
        ctx.memory_info, token_ids.data(), token_ids.size(),
        token_shape.data(), token_shape.size()));

    // Legacy mask input (exports made May to December 2026 only; newer text
    // encoders take the token ids alone). Always all ones: Stable Diffusion runs
    // CLIP without masking the padding and the UNet was trained on those
    // embeddings. Zeros on the padding gave every image a brownish, painting-like
    // look (Dec 2026).
    // Declared outside the if-block so its backing buffer outlives the Ort::Value
    // that references it; CreateTensor holds a raw pointer, not a copy.
    std::vector<int64_t> attn_mask;
    std::vector<const char*> in_names = {ctx.te_input.c_str()};
    if (ctx.te_has_attn_mask) {
        attn_mask.assign(kChunkLength, 1);
        te_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            ctx.memory_info, attn_mask.data(), attn_mask.size(),
            token_shape.data(), token_shape.size()));
        in_names.push_back(ctx.te_attn_mask.c_str());
    }

    const char* out_names[] = {ctx.te_output.c_str()};
    auto te_out = ctx.text_encoder.Run(Ort::RunOptions{nullptr},
                                       in_names.data(), te_inputs.data(), te_inputs.size(),
                                       out_names, 1);
    Logger::info("  text encoder run: " + fmtMs(tEnc));

    const auto shape = te_out.front().GetTensorTypeAndShapeInfo().GetShape();
    dim = static_cast<int>(shape[2]);
    auto embedding = tensorToFloat(te_out.front());
    if (chunkWeighted(chunk))
        applyTokenWeights(embedding, chunk.weights, kChunkLength, dim);
    return embedding;
}

std::vector<float> encodeText(const Plan& plan,
                              const std::string& prompt,
                              GenerationContext& ctx,
                              std::vector<int64_t>& out_shape) {
    std::vector<float> embedding;
    int dim = 0;
    for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
        const Chunk& chunk = plan.chunks[i];
        std::string ids_str;
        for (int k = 0; k < std::min((int)chunk.ids.size(), 12); ++k)
            ids_str += std::to_string(chunk.ids[k]) + " ";
        Logger::info("encodeText: " + std::to_string(chunk.ids.size()) + " tokens"
                     + (chunkWeighted(chunk) ? "  [weighted]" : "")
                     + chunkLabel(plan, i)
                     + "  ids=[" + ids_str + "...]"
                     + "  prompt=\"" + prompt.substr(0, 60) + (prompt.size() > 60 ? "..." : "") + "\"");
        const auto part = encodeChunk(chunk, ctx, dim);
        embedding.insert(embedding.end(), part.begin(), part.end());
    }
    out_shape = {1, static_cast<int64_t>(kChunkLength * plan.chunks.size()), dim};

    {
        float mn = 1e9f, mx = -1e9f, sum = 0.0f;
        for (float v : embedding) { mn = std::min(mn, v); mx = std::max(mx, v); sum += v; }
        Logger::info("  embedding stats: min=" + std::to_string(mn)
                     + "  max=" + std::to_string(mx)
                     + "  mean=" + std::to_string(sum / static_cast<float>(embedding.size())));
    }

    return embedding;
}

// ── SDXL dual-encoder ────────────────────────────────────────────────────────

// One chunk through both encoders → (77, dim1 + dim2), weights applied.
// `pooled` receives the pooled output of encoder 2 for this chunk.
static std::vector<float> encodeChunkSDXL(const Chunk& chunk, GenerationContext& ctx,
                                          int& dim_total, std::vector<float>& pooled) {
    std::vector<int64_t> token_ids = chunk.ids;
    const bool weighted = chunkWeighted(chunk);

    // The second encoder (OpenCLIP-G) gets its own ids: same tokens, but padded
    // with id 0 ("!") after the first end-of-text token, as its reference
    // tokenizer does; CLIP-L pads with end-of-text. The padding is not masked
    // (see encodeChunk), so its positions reach the UNet: padded with
    // end-of-text, encoder 2 returns unrelated embeddings there (cosine 0.03 to
    // 0.19 against the reference padding, Dec 2026). Real positions and the
    // pooled output do not depend on the padding.
    std::vector<int64_t> token_ids_2 = token_ids;
    {
        constexpr int64_t EOS = 49407;
        constexpr int64_t PAD_G = 0;
        auto eos = std::find(token_ids_2.begin(), token_ids_2.end(), EOS);
        if (eos != token_ids_2.end())
            std::fill(eos + 1, token_ids_2.end(), PAD_G);
    }

    std::vector<int64_t> token_shape = {1, kChunkLength};

    // Legacy mask input, shared by both encoders (exports made May to December
    // 2026 only). Always all ones: the padding is never masked for CLIP, see
    // encodeChunk above.
    std::vector<int64_t> attn_mask_data;
    if (ctx.te_has_attn_mask || ctx.te2_has_attn_mask)
        attn_mask_data.assign(kChunkLength, 1);

    // ── Encoder 1: CLIP-L → (1, 77, 768) ─────────────────────────────────────
    std::vector<Ort::Value> enc1_inputs;
    enc1_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
        ctx.memory_info, token_ids.data(), token_ids.size(),
        token_shape.data(), token_shape.size()));
    std::vector<const char*> enc1_in = {ctx.te_input.c_str()};
    if (ctx.te_has_attn_mask) {
        enc1_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            ctx.memory_info, attn_mask_data.data(), attn_mask_data.size(),
            token_shape.data(), token_shape.size()));
        enc1_in.push_back(ctx.te_attn_mask.c_str());
    }
    const char* enc1_out[] = {ctx.te_output.c_str()};
    auto tEnc1 = Clock::now();
    auto enc1_result = ctx.text_encoder.Run(Ort::RunOptions{nullptr},
                                            enc1_in.data(), enc1_inputs.data(), enc1_inputs.size(),
                                            enc1_out, 1);
    Logger::info("  CLIP-L run: " + fmtMs(tEnc1));
    auto shape1 = enc1_result.front().GetTensorTypeAndShapeInfo().GetShape();
    auto emb1   = tensorToFloat(enc1_result.front());
    const int dim1 = static_cast<int>(shape1[2]); // 768

    // ── Encoder 2: OpenCLIP-G → (1, 77, 1280) + pooled (1, 1280) ─────────────
    std::vector<Ort::Value> enc2_inputs;
    enc2_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
        ctx.memory_info, token_ids_2.data(), token_ids_2.size(),
        token_shape.data(), token_shape.size()));
    std::vector<const char*> enc2_in = {ctx.te2_input.c_str()};
    if (ctx.te2_has_attn_mask) {
        enc2_inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            ctx.memory_info, attn_mask_data.data(), attn_mask_data.size(),
            token_shape.data(), token_shape.size()));
        enc2_in.push_back(ctx.te2_attn_mask.c_str());
    }
    const char* enc2_out[] = {ctx.te2_output.c_str(), ctx.te2_pooled.c_str()};
    auto tEnc2 = Clock::now();
    auto enc2_result = ctx.text_encoder_2.Run(Ort::RunOptions{nullptr},
                                              enc2_in.data(), enc2_inputs.data(), enc2_inputs.size(),
                                              enc2_out, 2);
    Logger::info("  OpenCLIP-G run: " + fmtMs(tEnc2));
    auto shape2 = enc2_result[0].GetTensorTypeAndShapeInfo().GetShape();
    auto emb2   = tensorToFloat(enc2_result[0]);
    const int dim2 = static_cast<int>(shape2[2]); // 1280

    pooled = tensorToFloat(enc2_result[1]);

    // Apply weights to both encoder outputs before concatenation.
    if (weighted) {
        Logger::info("  applying weights: CLIP-L");
        applyTokenWeights(emb1, chunk.weights, kChunkLength, dim1);
        Logger::info("  applying weights: OpenCLIP-G");
        applyTokenWeights(emb2, chunk.weights, kChunkLength, dim2);
    }

    // ── Concatenate along embedding dim → (77, dim1+dim2) ────────────────────
    dim_total = dim1 + dim2;
    std::vector<float> combined(static_cast<std::size_t>(kChunkLength) * dim_total);
    // Offsets counted in the iterators' own type, not in int.
    const std::ptrdiff_t d1 = dim1, d2 = dim2, dAll = dim_total;
    for (std::ptrdiff_t s = 0; s < kChunkLength; ++s) {
        std::copy(emb1.begin() + s * d1, emb1.begin() + (s + 1) * d1,
                  combined.begin() + s * dAll);
        std::copy(emb2.begin() + s * d2, emb2.begin() + (s + 1) * d2,
                  combined.begin() + s * dAll + d1);
    }
    return combined;
}

std::vector<float> encodeTextSDXL(const Plan& plan,
                                  const std::string& prompt,
                                  GenerationContext& ctx,
                                  std::vector<int64_t>& out_shape,
                                  std::vector<float>& out_pooled) {
    std::vector<float> combined;
    int dim_total = 0;
    for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
        const Chunk& chunk = plan.chunks[i];
        Logger::info("encodeTextSDXL: " + std::to_string(chunk.ids.size()) + " tokens"
                     + (chunkWeighted(chunk) ? "  [weighted]" : "")
                     + chunkLabel(plan, i)
                     + "  prompt=\"" + prompt.substr(0, 80) + (prompt.size() > 80 ? "..." : "") + "\"");
        // The pooled vector of the first chunk stands for the prompt.
        std::vector<float> pooled;
        const auto part = encodeChunkSDXL(chunk, ctx, dim_total, pooled);
        if (i == 0) out_pooled = std::move(pooled);
        combined.insert(combined.end(), part.begin(), part.end());
    }
    const int seq_len = kChunkLength * static_cast<int>(plan.chunks.size());
    out_shape = {1, seq_len, dim_total};
    {
        float mn = 1e9f, mx = -1e9f, sum = 0.0f;
        for (float v : combined) { mn = std::min(mn, v); mx = std::max(mx, v); sum += v; }
        Logger::info("  SDXL embedding [1," + std::to_string(seq_len) + "," + std::to_string(dim_total) + "]"
                     + "  pooled:[1," + std::to_string(out_pooled.size()) + "]"
                     + "  min=" + std::to_string(mn)
                     + "  max=" + std::to_string(mx)
                     + "  mean=" + std::to_string(sum / static_cast<float>(combined.size())));
    }
    return combined;
}

} // namespace sd
