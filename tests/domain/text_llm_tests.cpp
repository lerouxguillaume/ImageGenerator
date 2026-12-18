#include "TestSupport.hpp"

#include "llm/EnhanceRequest.hpp"
#include "llm/EnhancementApply.hpp"
#include "llm/EnhancerSession.hpp"
#include "llm/LlmAnswer.hpp"
#include "llm/NullPromptEnhancer.hpp"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// ── The request of an Enhance (the window's bar and the enhance command) ─────
void testEnhanceRequest() {
    // What was asked for wins; without it the model's hint; without both, nothing.
    LLMRequest r = llm::requestFor("a knight", "make it cinematic", "anime style", ModelType::SDXL);
    CHECK(r.prompt == "a knight" && r.instruction == "make it cinematic");
    CHECK(r.model == ModelType::SDXL && r.strength == llm::kEnhanceStrength);
    r = llm::requestFor("a knight", "", "anime style", ModelType::SD15);
    CHECK(r.instruction == "anime style" && r.model == ModelType::SD15);
    CHECK(llm::requestFor("a knight", "", "", ModelType::SD15).instruction.empty());
}

// ── Applying an LLM enhancement to the prompt fields ──────────────────────────
void testEnhancementApply() {
    const std::string pos = "a knight, castle";
    const std::string neg = "blurry";

    // A failure contributes nothing: the caller leaves both fields alone. (It
    // used to come back as "original prompt + canned negative" and be merged.)
    CHECK(!llm::applyEnhancement(pos, pos, neg, LLMResponse::failure("cut off")));
    {
        NullPromptEnhancer none;
        const LLMResponse r = none.transform({pos, "", ModelType::SD15, 0.5f}, {});
        CHECK(!r.ok && !r.error.empty() && r.negative_prompt.empty());
        CHECK(!llm::applyEnhancement(pos, pos, neg, r));
    }

    // Success: the answer replaces the positive it rewrote, the negative is merged.
    const LLMResponse ok{"a knight, castle, golden hour", "blurry, watermark", true, {}};
    CHECK(ok.ok);
    {
        const auto t = llm::applyEnhancement(pos, pos, neg, ok);
        CHECK(t.has_value());
        if (t) {
            CHECK(t->positive == "a knight, castle, golden hour");
            CHECK(t->positive.find("golden hour") != std::string::npos);
            CHECK(t->negative.find("blurry") != std::string::npos);
            CHECK(t->negative.find("watermark") != std::string::npos);
        }
    }
    // An answer with no negative prompt leaves the user's negative as it was.
    {
        const LLMResponse posOnly{"a knight, castle, golden hour", "", true, {}};
        const auto t = llm::applyEnhancement(pos, pos, neg, posOnly);
        CHECK(t.has_value());
        if (t) {
            CHECK(t->positive.find("golden hour") != std::string::npos);
            CHECK(t->negative == neg);
        }
    }
    // Text typed while the model was running stays.
    {
        const auto t = llm::applyEnhancement(pos, pos + ", red cape", neg + ", extra fingers", ok);
        CHECK(t.has_value());
        if (t) {
            CHECK(t->positive.find("red cape") != std::string::npos);
            CHECK(t->positive.find("golden hour") != std::string::npos);
            CHECK(t->negative.find("extra fingers") != std::string::npos);
            CHECK(t->negative.find("watermark") != std::string::npos);
        }
    }
    // A tag deleted while the model was running does not come back on its own.
    {
        const LLMResponse r{"a knight, golden hour", "", true, {}};
        const auto t = llm::applyEnhancement(pos, "a knight", neg, r);
        CHECK(t && t->positive == "a knight, golden hour");
    }
    // Enhancing the enhanced text again does not pile up: each answer rewords
    // the previous one (sentences never match chunk for chunk), and used to be
    // added to it ("...forest glade., huddled...", 900 characters after four).
    {
        const std::string answers[] = {
            "A weary knight rests in a forest glade.",
            "A weary knight, huddled by a small fire, rests in a misty forest glade.",
            "A tired knight sits by a fire in a misty glade, soft morning light.",
            "A tired knight by a campfire, misty glade, soft morning light, detailed armor.",
        };
        std::string field = "a knight in a forest";
        for (const auto& a : answers) {
            const auto t = llm::applyEnhancement(field, field, neg, LLMResponse{a, "", true, {}});
            CHECK(t && t->positive == a);
            if (t) field = t->positive;
        }
    }
    // Text added after an answer that ends a sentence: no "., " join.
    {
        const LLMResponse r{"A knight rests in a forest glade.", "", true, {}};
        const auto t = llm::applyEnhancement(pos, pos + ", red cape", neg, r);
        CHECK(t && t->positive == "A knight rests in a forest glade, red cape");
        const LLMResponse r2{"A knight, resting in a glade.", "", true, {}};
        const auto t2 = llm::applyEnhancement(pos, "red cape, " + pos, neg, r2);
        CHECK(t2 && t2->positive == "A knight, resting in a glade, red cape");
    }
    // An answer the parser finds no subject in changes nothing in the positive.
    {
        const LLMResponse r{" , ", "watermark", true, {}};
        const auto t = llm::applyEnhancement(pos, pos, neg, r);
        CHECK(t && t->positive == pos && t->negative == "blurry, watermark");
    }

    // Words typed since the previous answer are the user's: the model was given
    // them, and when its rewrite leaves them out they are put back after it
    // (QA pass 7: "wearing a red cape" and "(red cape:1.3)" were lost).
    {
        const std::string a1 = "A chivalrous knight clad in silver armor, stands proudly, "
                               "rendered in photorealistic high quality.";
        const std::string a2 = "A chivalrous knight clad in silver armor, adorned with enamel, "
                               "stands proudly, rendered in photorealistic high quality.";
        const auto t1 = llm::applyEnhancement("a knight", "a knight", neg, LLMResponse{a1, "", true, {}});
        CHECK(t1 && t1->positive == a1);
        // Typed at the end, dropped by the rewrite: kept, once, after it.
        std::string field = a1 + ", wearing a red cape";
        const auto t2 = llm::applyEnhancement(field, field, neg, LLMResponse{a2, "", true, {}}, a1);
        const std::string kept = "A chivalrous knight clad in silver armor, adorned with enamel, "
                                 "stands proudly, rendered in photorealistic high quality, "
                                 "wearing a red cape";
        CHECK(t2 && t2->positive == kept);
        // Without the previous answer the old rule applies: the rewrite replaces all.
        const auto t2old = llm::applyEnhancement(field, field, neg, LLMResponse{a2, "", true, {}});
        CHECK(t2old && t2old->positive == a2);
        // Enhanced again without touching the field: still there, still once,
        // and nothing of the previous answer comes back.
        const auto t3 = llm::applyEnhancement(kept, kept, neg, LLMResponse{a1, "", true, {}}, a2);
        CHECK(t3 && t3->positive == "A chivalrous knight clad in silver armor, stands proudly, "
                                    "rendered in photorealistic high quality, wearing a red cape");
        // Typed in the middle and taken up by the rewrite in a sentence: not repeated.
        field = "A chivalrous knight clad in silver armor, green eyes, stands proudly, "
                "rendered in photorealistic high quality.";
        const std::string a3 = "A chivalrous knight clad in silver armor, his green eyes gleaming, "
                               "rendered in photorealistic high quality.";
        const auto t4 = llm::applyEnhancement(field, field, neg, LLMResponse{a3, "", true, {}}, a1);
        CHECK(t4 && t4->positive == a3);
        // Whole words only: "red" is not found in "adorned".
        field = a1 + ", red";
        const auto t5 = llm::applyEnhancement(field, field, neg, LLMResponse{a2, "", true, {}}, a1);
        CHECK(t5 && t5->positive.ends_with("high quality, red"));
        // A weighted token keeps its weight, dropped or not by the rewrite.
        field = a1 + ", (red cape:1.3)";
        const auto t6 = llm::applyEnhancement(field, field, neg, LLMResponse{a2, "", true, {}}, a1);
        CHECK(t6 && t6->positive.ends_with("high quality, (red cape:1.3)"));
        const auto t7 = llm::applyEnhancement(field, field, neg,
                                              LLMResponse{a2 + ", red cape", "", true, {}}, a1);
        CHECK(t7 && t7->positive.ends_with("high quality., (red cape:1.3)"));
        // A new prompt typed over the old answer is replaced as a whole.
        const auto t8 = llm::applyEnhancement("a dragon, red scales", "a dragon, red scales", neg,
                                              LLMResponse{"A dragon with crimson scales.", "", true, {}}, a1);
        CHECK(t8 && t8->positive == "A dragon with crimson scales.");
    }

    // Negatives the model added go when the prompt is a new one; typed ones stay
    // (QA pass 9: negatives of earlier, unrelated prompts piled up).
    {
        const std::string k1 = "A knight in silver armor, castle at dusk.";
        const auto e1 = llm::applyEnhancement("a knight", "a knight", "blurry",
                                              LLMResponse{k1, "blurry, rusty armor, extra limbs", true, {}});
        CHECK(e1 && e1->negative == "blurry, rusty armor, extra limbs");
        // "blurry" was typed: not the model's, although the model named it too.
        CHECK(e1 && (e1->modelNegatives == std::vector<std::string>{"rusty armor", "extra limbs"}));
        if (!e1) return;

        // The same prompt enhanced again: the negatives add up.
        const std::string k2 = "A knight in silver armor, castle at dusk, golden light.";
        const auto e2 = llm::applyEnhancement(k1, k1, e1->negative,
                                              LLMResponse{k2, "Watermark, extra limbs", true, {}},
                                              k1, e1->modelNegatives);
        CHECK(e2 && e2->negative == "blurry, rusty armor, extra limbs, Watermark");
        CHECK(e2 && (e2->modelNegatives
                     == std::vector<std::string>{"rusty armor", "extra limbs", "watermark"}));
        if (!e2) return;

        // A new prompt, and a negative typed by hand since: the model's old
        // negatives go, the typed ones stay, the new answer's are added.
        const std::string typedNeg = e2->negative + ", text";
        const auto e3 = llm::applyEnhancement("a bowl of ramen", "a bowl of ramen", typedNeg,
                                              LLMResponse{"A steaming bowl of ramen.", "overcooked", true, {}},
                                              k2, e2->modelNegatives);
        CHECK(e3 && e3->negative == "blurry, text, overcooked");
        CHECK(e3 && (e3->modelNegatives == std::vector<std::string>{"overcooked"}));

        // A new prompt whose answer has no negative leaves the typed ones only.
        const auto e4 = llm::applyEnhancement("a bowl of ramen", "a bowl of ramen", typedNeg,
                                              LLMResponse{"A steaming bowl of ramen.", "", true, {}},
                                              k2, e2->modelNegatives);
        CHECK(e4 && e4->negative == "blurry, text" && e4->modelNegatives.empty());

        // A model negative that is a sentence or names the subject is left out
        // (QA pass 9: "a poorly made bowl of ramen, with a sad, congealed mess of
        // noodles" put the ramen in the negative). The field's own are not filtered.
        const auto f1 = llm::applyEnhancement(
            "a bowl of ramen", "a bowl of ramen", "bad ramen, blurry",
            LLMResponse{"A steaming bowl of ramen.",
                        "a poorly made bowl of ramen, with a sad, congealed mess of noodles, "
                        "low quality, Soggy Ramen, a plate that is far too small, of",
                        true, {}});
        CHECK(f1 && f1->negative == "bad ramen, blurry, with a sad, congealed mess of noodles, "
                                    "low quality, of");
        CHECK(f1 && (f1->droppedNegatives == std::vector<std::string>{
                         "a poorly made bowl of ramen", "Soggy Ramen",
                         "a plate that is far too small"}));
        CHECK(f1 && (f1->modelNegatives == std::vector<std::string>{
                         "with a sad", "congealed mess of noodles", "low quality", "of"}));
        // Whole words, small words ignored: "cat" is not in "scattered", and the
        // "a" / "of" of the subject drop nothing.
        const auto f2 = llm::applyEnhancement(
            "a cat of the north", "a cat of the north", "",
            LLMResponse{"A cat of the north.", "scattered light, a bad drawing, lack of detail, "
                                               "the cat, north wind", true, {}});
        CHECK(f2 && f2->negative == "scattered light, a bad drawing, lack of detail");
        CHECK(f2 && f2->droppedNegatives.size() == 2);

        // A failure changes nothing, so the caller's list is not touched either.
        CHECK(!llm::applyEnhancement("a bowl of ramen", "a bowl of ramen", typedNeg,
                                     LLMResponse::failure("cut off"), k2, e2->modelNegatives));
    }
}

void testLlmAnswer() {
    // The plain answer, and the positive alone.
    {
        const auto r = llm::parseAnswer(R"({"prompt":"a knight","negative_prompt":"blurry"})");
        CHECK(r && r->ok && r->prompt == "a knight" && r->negative_prompt == "blurry");
        const auto p = llm::parseAnswer(R"({"prompt":"a knight"})");
        CHECK(p && p->prompt == "a knight" && p->negative_prompt.empty());
    }
    // Wrapped in an array, with text around it.
    {
        const auto r = llm::parseAnswer(R"(Here: [{ "prompt": "a {brave} knight", "negative_prompt": "" }] done)");
        CHECK(r && r->prompt == "a {brave} knight");
    }
    // Extra keys are ignored (QA pass 7, C2: the answer was refused for them).
    {
        const auto r = llm::parseAnswer(
            R"([{ "prompt": "a knight", "negative_prompt": "blurry", "style": "photorealistic",)"
            R"( "strength": "strong", "lighting": {"kind": "golden hour"} }])");
        CHECK(r && r->prompt == "a knight" && r->negative_prompt == "blurry");
    }
    // Not an answer: no prompt, an empty one, wrong types, cut off, no JSON.
    CHECK(!llm::parseAnswer(R"({"negative_prompt":"blurry"})"));
    CHECK(!llm::parseAnswer(R"({"prompt":""})"));
    CHECK(!llm::parseAnswer(R"({"prompt":["a knight"]})"));
    CHECK(!llm::parseAnswer(R"({"prompt":"a knight","negative_prompt":3})"));
    CHECK(!llm::parseAnswer(R"({"prompt":"a knight","negative_prompt":"blur)"));
    CHECK(!llm::parseAnswer("I cannot help with that."));
    CHECK(!llm::parseAnswer(""));
    // A negative prompt written inside the prompt string does not stay in the
    // positive (QA pass 8, C6: "worst quality, ..." was pasted into Positive).
    {
        const auto r = llm::parseAnswer(
            R"({"prompt":"A knight, (golden crown:1.30), negative_prompt: worst quality, blurry"})");
        CHECK(r && r->prompt == "A knight, (golden crown:1.30)"
                && r->negative_prompt == "worst quality, blurry");
        // The answer's own negative wins; the leaked one is dropped.
        const auto own = llm::parseAnswer(
            R"({"prompt":"A knight. Negative prompt: blurry","negative_prompt":"watermark"})");
        CHECK(own && own->prompt == "A knight." && own->negative_prompt == "watermark");
        // The words in a sentence are not a label.
        const auto words = llm::parseAnswer(R"({"prompt":"a poster about the negative prompt trick"})");
        CHECK(words && words->prompt == "a poster about the negative prompt trick"
                    && words->negative_prompt.empty());
        // Nothing left before the label: not an answer.
        CHECK(!llm::parseAnswer(R"({"prompt":"negative_prompt: blurry"})"));
    }
    // The first valid object wins.
    {
        const auto r = llm::parseAnswer(R"({"note":"x"} {"prompt":"first"} {"prompt":"second"})");
        CHECK(r && r->prompt == "first");
    }
}

// ── The enhancer's model: load, park, Enhance (llm::EnhancerSession) ──────────
namespace {

// What the stand-ins share with the test: the folders asked, how many loads
// may end, whether a load gives a usable model, and an Enhance held until stopped.
struct FakeLlm {
    std::mutex              m;
    std::condition_variable cv;
    std::vector<std::string> dirs;
    int  allowed = 0;
    bool usable  = true;
    bool holdEnhance = false;
    int  freed   = 0;
    void release(int n = 1) {
        { std::lock_guard lock(m); allowed += n; }
        cv.notify_all();
    }
};

class FakeEnhancer final : public IPromptEnhancer {
public:
    FakeEnhancer(std::shared_ptr<FakeLlm> llm, bool available) : llm_(std::move(llm)), available_(available) {}
    LLMResponse transform(const LLMRequest& req, std::stop_token stop) override {
        bool hold = false;
        { std::lock_guard lock(llm_->m); hold = llm_->holdEnhance; }
        while (hold && !stop.stop_requested()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (stop.stop_requested()) return LLMResponse::failure("stopped");
        return {"better " + req.prompt, "blurry", true, {}};
    }
    bool isAvailable() const override { return available_; }
private:
    std::shared_ptr<FakeLlm> llm_;
    bool available_;
};

llm::EnhancerSession makeSession(const std::shared_ptr<FakeLlm>& fake) {
    return llm::EnhancerSession(
        [fake](const std::string& dir) -> std::unique_ptr<IPromptEnhancer> {
            std::unique_lock lock(fake->m);
            fake->dirs.push_back(dir);
            const int me = static_cast<int>(fake->dirs.size());
            fake->cv.wait(lock, [&] { return fake->allowed >= me; });
            return std::make_unique<FakeEnhancer>(fake, fake->usable && dir != "bad");
        },
        [fake] { std::lock_guard lock(fake->m); ++fake->freed; });
}

// Polls until no load runs, gathering what the polls said.
llm::EnhancerSession::Polled settle(llm::EnhancerSession& s, bool busy) {
    llm::EnhancerSession::Polled all;
    for (int i = 0; i < 5000; ++i) {
        const auto p = s.poll(busy);
        all.wantsRequest = all.wantsRequest || p.wantsRequest;
        if (!p.error.empty()) all.error = p.error;
        if (p.ended) { all.ended = true; all.answer = p.answer; }
        if (!s.loading()) return all;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return all;
}

// Polls until the Enhance has ended.
llm::EnhancerSession::Polled finish(llm::EnhancerSession& s) {
    for (int i = 0; i < 5000; ++i) {
        const auto p = s.poll(false);
        if (p.ended) return p;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return {};
}

LLMRequest request(const std::string& prompt) { return {prompt, "", ModelType::SD15, 1.0f}; }

} // namespace

void testEnhancerSession() {
    using S = llm::EnhancerSession;

    // No folder: nothing loaded, the bar not offered.
    {
        auto fake = std::make_shared<FakeLlm>();
        S s = makeSession(fake);
        s.setFolder("", false);
        CHECK(s.state() == S::State::Unloaded && !s.offered() && !s.loading());
    }
    // A folder: loading (not offered), then ready; an Enhance gives its answer.
    {
        auto fake = std::make_shared<FakeLlm>();
        S s = makeSession(fake);
        s.setFolder("llm", false);
        CHECK(s.state() == S::State::Loading && !s.offered());
        fake->release();
        const auto p = settle(s, false);
        CHECK(s.state() == S::State::Ready && s.offered() && !p.wantsRequest && p.error.empty());
        CHECK(fake->dirs == std::vector<std::string>{"llm"});
        CHECK(fake->freed == 1);   // the image model was given back before the load
        CHECK(s.enhance(true) == S::Ask::Refused);      // a run is alive
        CHECK(s.enhance(false) == S::Ask::StartNow);
        s.start(request("a cat"));
        CHECK(s.state() == S::State::Enhancing);
        const auto done = finish(s);
        CHECK(done.ended && done.answer && done.answer->prompt == "better a cat");
        CHECK(s.state() == S::State::Ready);

        // Parked before a run: offered still; the next Enhance gives the image
        // model back, loads again, then asks for the request.
        s.park();
        CHECK(s.state() == S::State::Parked && s.offered());
        CHECK(s.enhance(false) == S::Ask::AfterLoad);
        CHECK(fake->freed == 2 && s.loading() && !s.offered());
        CHECK(s.enhance(false) == S::Ask::AfterLoad && fake->freed == 2);   // one load, one release
        fake->release();
        const auto reload = settle(s, false);
        CHECK(reload.wantsRequest && reload.error.empty() && s.state() == S::State::Ready);
        CHECK((fake->dirs == std::vector<std::string>{"llm", "llm"}));
    }
    // A load that ends during a run: given back at once, the waiting Enhance told why.
    {
        auto fake = std::make_shared<FakeLlm>();
        S s = makeSession(fake);
        s.setFolder("llm", false);
        fake->release();
        settle(s, false);
        s.park();
        CHECK(s.enhance(false) == S::Ask::AfterLoad);
        fake->release();
        const auto p = settle(s, true);
        CHECK(!p.wantsRequest && p.error == "a generation started first, try again when it is done");
        CHECK(s.state() == S::State::Parked && s.offered());
    }
    // A first load that fails hides the bar; a reload that fails keeps it, with the reason.
    {
        auto fake = std::make_shared<FakeLlm>();
        S s = makeSession(fake);
        s.setFolder("bad", false);
        fake->release();
        settle(s, false);
        CHECK(s.state() == S::State::Unloaded && !s.offered());

        s.setFolder("llm", false);
        fake->release();
        settle(s, false);
        s.park();
        { std::lock_guard lock(fake->m); fake->usable = false; }
        CHECK(s.enhance(false) == S::Ask::AfterLoad);
        fake->release();
        const auto p = settle(s, false);
        CHECK(p.error == "the language model could not be loaded" && !p.wantsRequest);
        CHECK(s.state() == S::State::Parked && s.offered());
    }
    // Another folder during a load: that load is dropped, the new one loaded;
    // an empty one leaves no model.
    {
        auto fake = std::make_shared<FakeLlm>();
        S s = makeSession(fake);
        s.setFolder("a", false);
        s.setFolder("b", false);
        fake->release(2);
        settle(s, false);
        CHECK((fake->dirs == std::vector<std::string>{"a", "b"}) && s.state() == S::State::Ready);

        auto fake2 = std::make_shared<FakeLlm>();
        S s2 = makeSession(fake2);
        s2.setFolder("a", false);
        s2.setFolder("", false);
        fake2->release();
        settle(s2, false);
        CHECK(fake2->dirs == std::vector<std::string>{"a"} && s2.state() == S::State::Unloaded && !s2.offered());
    }
    // Another folder with the image model loaded: given back before each load,
    // not for an empty folder.
    {
        auto fake = std::make_shared<FakeLlm>();
        S s = makeSession(fake);
        s.setFolder("", false);
        CHECK(fake->freed == 0);
        s.setFolder("a", false);
        CHECK(fake->freed == 1 && s.loading());
        fake->release();
        settle(s, false);
        s.setFolder("b", false);
        CHECK(fake->freed == 2 && s.state() == S::State::Loading);
        fake->release();
        settle(s, false);
        CHECK((fake->dirs == std::vector<std::string>{"a", "b"}) && s.state() == S::State::Ready);
    }
    // Another folder during a run: nothing loaded and nothing given back; the
    // bar stays, and the Enhance after the run loads the new folder.
    {
        auto fake = std::make_shared<FakeLlm>();
        S s = makeSession(fake);
        s.setFolder("a", false);
        fake->release();
        settle(s, false);
        s.park();
        s.setFolder("b", true);
        CHECK(fake->freed == 1 && !s.loading() && s.state() == S::State::Parked && s.offered());
        CHECK(s.enhance(true) == S::Ask::Refused);
        CHECK(s.enhance(false) == S::Ask::AfterLoad && fake->freed == 2);
        fake->release();
        const auto p = settle(s, false);
        CHECK(p.wantsRequest && s.state() == S::State::Ready);
        CHECK((fake->dirs == std::vector<std::string>{"a", "b"}));
    }
    // Another folder during a load, a run alive when that load ends: the load
    // is dropped and the new folder waits for an Enhance.
    {
        auto fake = std::make_shared<FakeLlm>();
        S s = makeSession(fake);
        s.setFolder("a", false);
        s.setFolder("b", true);
        fake->release();
        settle(s, true);
        CHECK(fake->dirs == std::vector<std::string>{"a"} && fake->freed == 1);
        CHECK(s.state() == S::State::Parked && s.offered());
    }
    // A run started during an Enhance stops it: its answer is not given.
    {
        auto fake = std::make_shared<FakeLlm>();
        S s = makeSession(fake);
        s.setFolder("llm", false);
        fake->release();
        settle(s, false);
        { std::lock_guard lock(fake->m); fake->holdEnhance = true; }
        s.start(request("a cat"));
        s.park();
        const auto p = finish(s);
        CHECK(p.ended && !p.answer && s.state() == S::State::Parked);
    }
    // Closed during an Enhance: it is stopped, not waited for.
    {
        auto fake = std::make_shared<FakeLlm>();
        const auto t0 = std::chrono::steady_clock::now();
        {
            S s = makeSession(fake);
            s.setFolder("llm", false);
            fake->release();
            settle(s, false);
            { std::lock_guard lock(fake->m); fake->holdEnhance = true; }
            s.start(request("a cat"));
        }
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3));
    }
}
