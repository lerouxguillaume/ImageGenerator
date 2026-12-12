#include "OrtLlmEnhancer.hpp"
#include "../family/ModelFamily.hpp"
#include "LlmAnswer.hpp"
#include "../managers/Logger.hpp"
#include <atomic>
#include <chrono>
#include <cctype>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

// ── GenAI implementation ──────────────────────────────────────────────────────

#ifdef USE_GENAI
#include "ort_genai.h"
#include <stdexcept>

// Local timing helpers — mirrors sd::fmtMs without pulling in SdUtils.hpp
namespace {
using Clock = std::chrono::steady_clock;
std::string fmtMs(Clock::time_point start) {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        Clock::now() - start).count();
    return std::to_string(ms) + " ms";
}

// A text of several lines (the chat prompt, an answer), one log line each, so
// that every line has its timestamp and a line of the text cannot pass for a
// line of the log. A one-line text stays between [ and ], as before.
void logText(const std::string& label, const std::string& text) {
    if (text.find('\n') == std::string::npos) {
        Logger::info(label + " [" + text + "]");
        return;
    }
    Logger::info(label);
    std::size_t start = 0;
    for (;;) {
        const std::size_t end = text.find('\n', start);
        std::string line = text.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        Logger::info("    | " + line);
        if (end == std::string::npos) break;
        start = end + 1;
    }
}
} // namespace

namespace {
// The library was entered (a model asked for): there is something to shut down.
std::atomic<bool> g_libraryUsed{false};
} // namespace

void OrtLlmEnhancer::shutdownLibrary() {
    if (!g_libraryUsed.exchange(false)) return;
    Logger::info("LLM library: shut down");
    OgaShutdown();
}

struct OrtLlmEnhancer::Impl {
    std::unique_ptr<OgaModel>     model;
    std::unique_ptr<OgaTokenizer> tokenizer;
    bool available = false;
};

// ── Streaming JSON completion tracker ────────────────────────────────────────
//
// Fed one character at a time from the token stream. Signals when the
// outermost JSON object is structurally complete so generation can stop
// immediately — before the model has a chance to drift into trailing text.
//
// State transitions (non-string context):
//   '{' → depth++; started = true
//   '}' → depth--; if depth == 0 → done = true, returns true
//   '"' → enter string context
// State transitions (string context):
//   '\' → arm escape
//   any after escape → disarm escape (character consumed)
//   '"' (unescaped) → leave string context
//
// Everything inside strings is invisible to the depth counter, so
//   "a knight in {fantasy armor}"  does NOT close the object.
struct JsonStreamTracker {
    int  depth    = 0;
    bool inString = false;
    bool escape   = false;
    bool done     = false;

    // Returns true exactly once: when the outermost '}' is written.
    bool feed(char c) {
        if (done) return false;

        if (escape) {
            escape = false;
            return false;
        }
        if (inString) {
            if (c == '\\') escape = true;
            else if (c == '"') inString = false;
            return false;
        }

        // Structural character (outside strings).
        if      (c == '"') { inString = true; }
        else if (c == '{') { ++depth; }
        else if (c == '}') {
            if (--depth == 0) { done = true; return true; }
        }
        return false;
    }

    bool isComplete() const { return done; }
};

// ── Prompt helpers ────────────────────────────────────────────────────────────

static std::string modelTypeGuidance(ModelType model) {
    if (model == ModelType::SDXL)
        return "STYLE: SDXL — write natural-language descriptive sentences forming a coherent scene. "
               "Order: subject → attributes → environment → composition → lighting → style → quality. "
               "Avoid keyword spam; maintain flow and coherence.";
    return "STYLE: SD 1.5 — write concise comma-separated tags. Order: subject → attributes → "
               "environment → composition → lighting → style → quality. "
               "Use strong visual keywords; avoid long sentences.";
}

static std::string strengthGuidance(float strength) {
    if (strength <= 0.3f)
        return "STRENGTH: minimal — fix grammar and add 1-2 quality tags only.";
    if (strength <= 0.7f)
        return "STRENGTH: moderate — improve detail, lighting, and composition "
               "while keeping the subject and intent unchanged.";
    return "STRENGTH: strong — substantially enhance style, atmosphere, and "
           "technical quality; preserve the core subject and intent.";
}

static std::string trimCopy(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

static int countWords(const std::string& text) {
    int  words   = 0;
    bool inWord  = false;
    for (const unsigned char ch : text) {
        if (std::isalnum(ch)) {
            if (!inWord) ++words;
            inWord = true;
        } else {
            inWord = false;
        }
    }
    return words;
}

static int countCommaGroups(const std::string& text) {
    int groups = 0;
    bool hasContent = false;
    for (char ch : text) {
        if (ch == ',') {
            if (hasContent) ++groups;
            hasContent = false;
            continue;
        }
        if (!std::isspace(static_cast<unsigned char>(ch)))
            hasContent = true;
    }
    if (hasContent) ++groups;
    return groups;
}

static bool isMinimalPrompt(const std::string& prompt) {
    const std::string trimmed = trimCopy(prompt);
    if (trimmed.empty()) return false;
    const int words = countWords(trimmed);
    const int groups = countCommaGroups(trimmed);
    return words <= 6 && groups <= 3;
}

// Build a Llama 3 single-turn chat prompt.
//
// The assistant turn is pre-filled with '{' so the model continues directly
// inside a JSON object — it cannot emit a preamble even if it tries.
//
// The prompt also shows one VALID and one INVALID example so the model has
// a concrete negative signal against wrapping the output in prose or markdown.
static std::string buildTransformPrompt(const std::string& prompt,
                                        const std::string& instruction,
                                        ModelType          model,
                                        float              strength) {
    const bool isSDXL = (model == ModelType::SDXL);
    const bool minimalPrompt = isMinimalPrompt(prompt);

    const std::string validExample = isSDXL
        ? "{\"prompt\":\"A detailed portrait of a woman with soft studio lighting, sharp focus on "
          "facial features, a clean neutral background, rendered in photorealistic high quality.\","
          "\"negative_prompt\":\"worst quality, low quality, blurry, bad anatomy, extra limbs, "
          "deformed face, watermark, text\"}"
        : "{\"prompt\":\"portrait of a woman, detailed face, soft studio lighting, clean background, "
          "sharp focus, masterpiece, best quality, highly detailed\","
          "\"negative_prompt\":\"worst quality, low quality, blurry, bad anatomy, extra limbs, "
          "deformed, watermark, text, signature\"}";

    const std::string sys =
        "You are a JSON generator function for Stable Diffusion prompts. "
        "You do NOT chat, explain, or reason. "
        "You output exactly one JSON object and stop immediately.\n\n"
        + modelTypeGuidance(model) + "\n"
        + strengthGuidance(strength) + "\n\n"
        "PROMPT STRUCTURE — cover these components in order when relevant:\n"
        "1. SUBJECT — who or what is depicted\n"
        "2. ATTRIBUTES — appearance, clothing, pose, expression\n"
        "3. ENVIRONMENT — setting, background, time of day\n"
        "4. COMPOSITION — framing, camera angle, shot type (e.g. close-up, wide shot)\n"
        "5. LIGHTING — cinematic, soft, dramatic, golden hour, etc.\n"
        "6. STYLE — realism, anime, oil painting, photographic, etc.\n"
        "7. QUALITY TAGS — masterpiece, best quality, highly detailed, sharp focus\n\n"
        "NEGATIVE PROMPT RULES:\n"
        "- Always output a negative_prompt.\n"
        "- It is a comma-separated list of short defect tags, one to three words each. "
          "No sentences.\n"
        "- Never name or describe the subject of the prompt in it.\n"
        "- Always include base negatives: worst quality, low quality, blurry, bad anatomy.\n"
        "- Add context-aware defect tags (e.g. extra limbs for characters, "
          "blurry background for landscapes, watermark, text).\n\n"
        "LENGTH RULES:\n"
        "- The prompt is at most 50 words. The image model ignores what comes after.\n"
        "- An original prompt that is already long and detailed is reworked within "
          "that length: improve its wording, do not add clauses to it.\n\n"
        "RULES:\n"
        "- Preserve the subject and original intent exactly.\n"
        "- Do not add elements unrelated to the subject or instruction.\n"
        "- Do not remove key elements from the original prompt.\n"
        "- Do not repeat the same words.\n"
        "- Do not turn the prompt into an explanation or description of intent.\n\n"
        + (minimalPrompt
            ? std::string(
                "MINIMAL SUBJECT RULES:\n"
                "- The original prompt is intentionally simple.\n"
                "- Keep the result simple and literal.\n"
                "- Do not invent a room, scenery, furniture, people, props, camera drama, or narrative context.\n"
                "- If extra detail is needed, limit it to material, color, surface finish, and lighting consistency.\n"
                "- Prefer a plain background and straightforward framing unless explicitly requested otherwise.\n\n")
            : std::string())
        + "STRICT COMPLETION RULE:\n"
        "- Output exactly one JSON object.\n"
        "- Stop immediately after the closing brace.\n"
        "- No markdown, no code fences, no explanations, no text before or after.\n\n"
        "VALID output (the only acceptable form):\n"
        + validExample + "\n\n"
        "INVALID output (will be rejected — do NOT produce this):\n"
        "Here is the improved prompt: "
        "{\"prompt\":\"...\",\"negative_prompt\":\"...\"}";

    const std::string effectiveInstruction =
        instruction.empty() ? "Improve the prompt quality and detail" : instruction;

    const std::string user =
        "ORIGINAL PROMPT: " + prompt +
        "\nINSTRUCTION: " + effectiveInstruction;

    return "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
           + sys + "<|eot_id|>"
           "<|start_header_id|>user<|end_header_id|>\n"
           + user + "<|eot_id|>"
           "<|start_header_id|>assistant<|end_header_id|>\n"
           "{";   // assistant turn pre-filled: model must continue from inside the JSON object
}

// ── Constructor / destructor ──────────────────────────────────────────────────

OrtLlmEnhancer::OrtLlmEnhancer(const std::string& modelDir)
    : impl_(std::make_unique<Impl>())
{
    Logger::info("=== OrtLlmEnhancer init ===");
    Logger::info("  modelDir: " + modelDir);
    auto tLoad = Clock::now();
    try {
        Logger::info("  loading OgaModel...");
        g_libraryUsed = true;
        impl_->model     = OgaModel::Create(modelDir.c_str());
        Logger::info("  loading OgaTokenizer...");
        impl_->tokenizer = OgaTokenizer::Create(*impl_->model);
        impl_->available = true;
        Logger::info("  ready in " + fmtMs(tLoad));
    } catch (const std::exception& e) {
        Logger::error("  FAILED in " + fmtMs(tLoad) + " — " + e.what());
    }
}

OrtLlmEnhancer::~OrtLlmEnhancer() = default;

bool OrtLlmEnhancer::isAvailable() const {
    return impl_ && impl_->available;
}

bool OrtLlmEnhancer::builtIn() { return true; }

LLMResponse OrtLlmEnhancer::transform(const LLMRequest& req, std::stop_token stop)
{
    // Room for the answer, on top of whatever the prompt takes. A fixed total
    // (it was 800) left almost nothing once the ~600-token system prompt and the
    // user's prompt were counted, so answers were cut off mid-JSON.
    constexpr int kMaxNewTokens = 400;

    if (!isAvailable()) {
        Logger::info("OrtLlmEnhancer::transform: skipped — model not available");
        return LLMResponse::failure("the LLM model is not loaded");
    }

    const std::string modelLabel = modelfamily::of(req.model).name;

    Logger::info("=== OrtLlmEnhancer::transform ===");
    Logger::info("  model:       " + modelLabel);
    Logger::info("  strength:    " + std::to_string(req.strength));
    Logger::info("  instruction: " + (req.instruction.empty() ? "(none)" : req.instruction));
    Logger::info("  prompt:      " + req.prompt);

    try {
        auto tTotal = Clock::now();

        // ── Build prompt (assistant turn pre-filled with '{') ─────────────────
        const std::string chatPrompt =
            buildTransformPrompt(req.prompt, req.instruction, req.model, req.strength);
        logText("  chat prompt:", chatPrompt);

        // ── Tokenise ──────────────────────────────────────────────────────────
        auto tTok = Clock::now();
        auto sequences = OgaSequences::Create();
        impl_->tokenizer->Encode(chatPrompt.c_str(), *sequences);
        const size_t inputTokens = sequences->SequenceCount(0);
        Logger::info("  tokenised: " + std::to_string(inputTokens) + " input tokens  ("
                     + fmtMs(tTok) + ")");

        // ── Generation params ─────────────────────────────────────────────────
        //
        // temperature=0.15: near-greedy sampling — structural tokens (quotes,
        //   colons, commas, braces) are highly deterministic; content inside
        //   values still varies enough for prompt quality.
        // No min_length: forcing tokens past natural EOS can corrupt a clean
        //   JSON close.
        auto genParams = OgaGeneratorParams::Create(*impl_->model);
        // max_length counts the prompt AND the generated tokens.
        genParams->SetSearchOption("max_length",
                                   static_cast<double>(inputTokens + kMaxNewTokens));
        genParams->SetSearchOption("temperature",          0.15);
        genParams->SetSearchOption("top_p",                0.9);
        genParams->SetSearchOption("repetition_penalty",   1.05);

        // ── Generate with streaming completion detection ───────────────────────
        //
        // The tracker is fed one character at a time from the decoded token
        // stream.  It signals the instant the outermost JSON object is closed
        // so we break before the model can emit any trailing text.
        //
        // The prefilled '{' that ends the chat prompt counts as the first
        // character of the object — it is fed to the tracker before the loop
        // so the tracker starts at depth=1.
        //
        // Fallback: if no valid completion is detected, the loop runs to natural
        // EOS (IsDone()) or max_length; llm::parseAnswer() then does a
        // post-hoc scan of whatever was collected.
        auto tGen      = Clock::now();
        auto generator = OgaGenerator::Create(*impl_->model, *genParams);
        generator->AppendTokenSequences(*sequences);
        auto tokStream = OgaTokenizerStream::Create(*impl_->tokenizer);

        JsonStreamTracker tracker;
        tracker.feed('{');  // account for the '{' pre-filled in the prompt

        std::string result;
        int  tokenCount         = 0;
        bool completedInStream  = false;

        while (!generator->IsDone()) {
            // One token is the longest a stop request has to wait.
            if (stop.stop_requested()) {
                Logger::info("  cancelled after " + std::to_string(tokenCount) + " tokens");
                return LLMResponse::failure("cancelled");
            }
            generator->GenerateNextToken();
            const auto seqLen   = generator->GetSequenceCount(0);
            const auto newToken = generator->GetSequenceData(0)[seqLen - 1];
            const std::string decoded = tokStream->Decode(newToken);
            result += decoded;
            ++tokenCount;

            // Feed every character of this (possibly multi-char) token.
            // If the tracker fires we break immediately — any characters decoded
            // in the same token beyond the closing '}' are harmless trailing
            // bytes that llm::parseAnswer() will ignore via depth counting.
            for (const char c : decoded) {
                if (tracker.feed(c)) {
                    completedInStream = true;
                    break;
                }
            }
            if (completedInStream) break;
        }

        const std::string stopReason = completedInStream ? "JSON complete" : "EOS/max_length";
        Logger::info("  generated " + std::to_string(tokenCount) + " tokens  stop=" + stopReason
                     + "  (" + fmtMs(tGen) + ")");

        // Strip model-specific EOS tokens that may appear on EOS/max_length paths.
        for (const char* tok : {"<|eot_id|>", "</s>", "<|end|>", "<eos>"}) {
            const std::string t(tok);
            for (auto p = result.find(t); p != std::string::npos; p = result.find(t))
                result.erase(p, t.size());
        }

        // Re-attach the prefilled '{' — the generation loop only captures tokens
        // produced after it, so the opening brace must be prepended.
        const std::string full = "{" + result;
        logText("  raw output:", full);

        // ── Extract and validate ───────────────────────────────────────────────
        if (auto parsed = llm::parseAnswer(full)) {
            Logger::info("  parsed prompt:    [" + parsed->prompt + "]");
            Logger::info("  parsed negative:  [" + parsed->negative_prompt + "]");
            Logger::info("  total time: " + fmtMs(tTotal));
            return *parsed;
        }

        // No usable answer: report it. Never hand back made-up text — the
        // caller merges whatever it receives into the user's prompts.
        const bool cutOff = !completedInStream && tokenCount >= kMaxNewTokens;
        Logger::error(std::string("  JSON extraction failed (")
                      + (cutOff ? "answer cut off at the token limit" : "no valid JSON object")
                      + ") — prompts left unchanged");
        return LLMResponse::failure(cutOff ? "the answer was too long and got cut off"
                                           : "the model did not return a usable prompt");

    } catch (const std::exception& e) {
        Logger::error(std::string("  EXCEPTION: ") + e.what() + " — prompts left unchanged");
        return LLMResponse::failure(std::string("LLM error: ") + e.what());
    }
}

// ── Stub when USE_GENAI is not defined ────────────────────────────────────────

#else

struct OrtLlmEnhancer::Impl { bool available = false; };

OrtLlmEnhancer::OrtLlmEnhancer(const std::string& modelDir)
    : impl_(std::make_unique<Impl>())
{
    Logger::info("OrtLlmEnhancer: built without USE_GENAI — enhancement disabled (modelDir=" + modelDir + ")");
}

OrtLlmEnhancer::~OrtLlmEnhancer() = default;
bool OrtLlmEnhancer::isAvailable() const { return false; }
bool OrtLlmEnhancer::builtIn() { return false; }
void OrtLlmEnhancer::shutdownLibrary() {}

LLMResponse OrtLlmEnhancer::transform(const LLMRequest&, std::stop_token) {
    return LLMResponse::failure("this build has no LLM support");
}

#endif
