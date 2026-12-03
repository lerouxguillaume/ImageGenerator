#include "SdTextEncoder.hpp"
#include "SdUtils.hpp"
#include "../../prompt/WeightedPrompt.hpp"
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

// Prompt pre-processing (tag stripping, A1111 weight groups) lives in
// prompt/WeightedPrompt.{hpp,cpp} so it is covered by the headless domain tests.
using WeightedPrompt::WeightedSegment;
using WeightedPrompt::stripAngleBracketTags;
using WeightedPrompt::parseWeightedPrompt;
using WeightedPrompt::anyWeighted;
using WeightedPrompt::stripToPlain;

// Count content tokens (BOS at [0], stop at first EOS=49407). With the default
// `maxLen` the count stops at what CLIP reads (75).
static int countContentTokens(ClipTokenizer& tokenizer, const std::string& text, int maxLen = 77) {
    constexpr int64_t EOS = 49407;
    auto ids = tokenizer.encode(text, maxLen);
    int n = 0;
    for (size_t k = 1; k < ids.size(); ++k) {
        if (ids[k] == EOS) break;
        ++n;
    }
    return n;
}

// CLIP reads 75 tokens (77 with begin and end); a longer prompt is cut there
// without any other sign, so say how much of it is not used.
static void warnIfTruncated(ClipTokenizer& tokenizer, const std::string& plain) {
    constexpr int kContentTokens = 75;
    const int n = countContentTokens(tokenizer, plain, 1024);
    if (n > kContentTokens)
        Logger::info("Prompt is " + std::to_string(n) + " tokens: CLIP reads "
                     + std::to_string(kContentTokens) + ", the last "
                     + std::to_string(n - kContentTokens) + " are ignored");
}

// Build per-token weight vector [seq_len=77].
// Position 0 (BOS) and trailing EOS/pad positions stay at 1.0.
static std::vector<float> buildTokenWeights(
    const std::vector<WeightedSegment>& segs,
    ClipTokenizer& tokenizer,
    int seq_len = 77)
{
    std::vector<float> weights(seq_len, 1.0f);
    int pos = 1;  // skip BOS at position 0
    for (const auto& seg : segs) {
        if (pos >= seq_len - 1) break;
        int n = countContentTokens(tokenizer, seg.text);
        for (int t = 0; t < n && pos < seq_len - 1; ++t, ++pos)
            weights[pos] = seg.weight;
    }
    return weights;
}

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

// ── SD 1.5 single-encoder ─────────────────────────────────────────────────────

std::vector<float> encodeText(const std::string& prompt,
                              ClipTokenizer& tokenizer,
                              GenerationContext& ctx,
                              std::vector<int64_t>& out_shape) {
    auto segs     = parseWeightedPrompt(stripAngleBracketTags(prompt));
    bool weighted = anyWeighted(segs);
    // Always tokenize the stripped text: a group whose weight came out as 1.0
    // ("(a knight:nan)", "(a knight:1.0)") must not leave its parentheses and
    // ":weight" suffix in the prompt.
    const std::string plain = stripToPlain(segs);

    auto token_ids = tokenizer.encode(plain);
    warnIfTruncated(tokenizer, plain);
    {
        std::string ids_str;
        for (int k = 0; k < std::min((int)token_ids.size(), 12); ++k)
            ids_str += std::to_string(token_ids[k]) + " ";
        Logger::info("encodeText: " + std::to_string(token_ids.size()) + " tokens"
                     + (weighted ? "  [weighted]" : "")
                     + "  ids=[" + ids_str + "...]"
                     + "  prompt=\"" + prompt.substr(0, 60) + (prompt.size() > 60 ? "..." : "") + "\"");
    }

    auto tEnc = Clock::now();
    std::vector<int64_t> token_shape = {1, 77};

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
        attn_mask.assign(77, 1);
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

    auto shape_info = te_out.front().GetTensorTypeAndShapeInfo();
    auto shape      = shape_info.GetShape();
    out_shape       = std::vector<int64_t>(shape.begin(), shape.end());

    auto embedding = tensorToFloat(te_out.front());
    const int dim  = static_cast<int>(out_shape[2]);

    if (weighted) {
        auto token_weights = buildTokenWeights(segs, tokenizer);
        applyTokenWeights(embedding, token_weights, 77, dim);
    }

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

std::vector<float> encodeTextSDXL(const std::string& prompt,
                                  ClipTokenizer& tokenizer,
                                  GenerationContext& ctx,
                                  std::vector<int64_t>& out_shape,
                                  std::vector<float>& out_pooled) {
    auto segs     = parseWeightedPrompt(stripAngleBracketTags(prompt));
    bool weighted = anyWeighted(segs);
    // Always tokenize the stripped text: a group whose weight came out as 1.0
    // ("(a knight:nan)", "(a knight:1.0)") must not leave its parentheses and
    // ":weight" suffix in the prompt.
    const std::string plain = stripToPlain(segs);

    auto token_ids = tokenizer.encode(plain);
    warnIfTruncated(tokenizer, plain);
    Logger::info("encodeTextSDXL: " + std::to_string(token_ids.size()) + " tokens"
                 + (weighted ? "  [weighted]" : "")
                 + "  prompt=\"" + prompt.substr(0, 80) + (prompt.size() > 80 ? "..." : "") + "\"");

    // The second encoder (OpenCLIP-G) gets its own ids: same tokens, but padded
    // with id 0 ("!") after the first end-of-text token, as its reference
    // tokenizer does; CLIP-L pads with end-of-text. The padding is not masked
    // (see encodeText), so its positions reach the UNet: padded with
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

    // Precompute per-token weights once; applied to both encoders below.
    std::vector<float> token_weights;
    if (weighted)
        token_weights = buildTokenWeights(segs, tokenizer);

    std::vector<int64_t> token_shape = {1, 77};

    // Legacy mask input, shared by both encoders (exports made May to December
    // 2026 only). Always all ones: the padding is never masked for CLIP, see
    // encodeText above.
    std::vector<int64_t> attn_mask_data;
    if (ctx.te_has_attn_mask || ctx.te2_has_attn_mask)
        attn_mask_data.assign(77, 1);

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

    out_pooled = tensorToFloat(enc2_result[1]);

    // Apply weights to both encoder outputs before concatenation.
    if (weighted) {
        Logger::info("  applying weights: CLIP-L");
        applyTokenWeights(emb1, token_weights, 77, dim1);
        Logger::info("  applying weights: OpenCLIP-G");
        applyTokenWeights(emb2, token_weights, 77, dim2);
    }

    // ── Concatenate along embedding dim → (1, 77, dim1+dim2) ─────────────────
    const int seq_len   = 77;
    const int dim_total = dim1 + dim2;
    std::vector<float> combined(seq_len * dim_total);
    for (int s = 0; s < seq_len; ++s) {
        std::copy(emb1.begin() + s * dim1, emb1.begin() + (s + 1) * dim1,
                  combined.begin() + s * dim_total);
        std::copy(emb2.begin() + s * dim2, emb2.begin() + (s + 1) * dim2,
                  combined.begin() + s * dim_total + dim1);
    }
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
