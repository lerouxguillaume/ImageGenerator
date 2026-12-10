#include "TestSupport.hpp"

#include "llm/EnhancementApply.hpp"
#include "llm/LlmAnswer.hpp"
#include "llm/NullPromptEnhancer.hpp"
#include "text/TextEditBuffer.hpp"

#include <string>
#include <vector>

// ── Text field editing: selection, clipboard edits, UTF-8, undo ───────────────
void testTextEditBuffer() {
    // Selection, replace-by-typing, cut.
    {
        TextEditBuffer b;
        b.setText("a knight, castle");
        CHECK(b.caret() == 16 && !b.hasSelection() && !b.canUndo());
        for (int i = 0; i < 6; ++i) b.moveLeft(true);
        CHECK(b.selectedText() == "castle");
        CHECK(b.insert("tower"));
        CHECK(b.text() == "a knight, tower" && !b.hasSelection());
        b.moveHome();
        b.moveRight(true);
        CHECK(b.cut() == "a" && b.text() == " knight, tower" && b.caret() == 0);
        CHECK(b.cut().empty());                       // nothing selected: no-op
        // Left / Right without Shift collapse a selection to its edge.
        b.selectAll();
        b.moveLeft();
        CHECK(b.caret() == 0 && !b.hasSelection());
        b.selectAll();
        b.moveRight();
        CHECK(b.caret() == static_cast<int>(b.text().size()));
        // Backspace / Delete remove the selection, not one more character.
        b.setText("abcdef");
        b.setCaret(1); b.setCaret(4, true);
        CHECK(b.backspace() && b.text() == "aef" && b.caret() == 1);
        b.setCaret(1); b.setCaret(2, true);
        CHECK(b.del() && b.text() == "af");
        b.moveHome();
        CHECK(!b.backspace());
        b.moveEnd();
        CHECK(!b.del());
    }
    // UTF-8: the caret and the erasing keys move by whole characters.
    {
        TextEditBuffer b;
        CHECK(b.insert("ch\xC3\xA2teau \xE2\x9C\x93"));     // "château ✓"
        CHECK(b.text().size() == 12);
        b.moveLeft();
        CHECK(b.caret() == 9);                                 // before the 3-byte ✓
        b.moveHome(); b.moveRight(); b.moveRight(); b.moveRight();
        CHECK(b.caret() == 4);                                 // after the 2-byte â
        CHECK(b.backspace() && b.text() == "chteau \xE2\x9C\x93" && b.caret() == 2);
        b.setText("\xC3\xA9t\xC3\xA9");                        // "été"
        b.setCaret(1);                                         // inside é: snapped
        CHECK(b.caret() == 0);
        CHECK(b.del() && b.text() == "t\xC3\xA9");
        b.moveEnd(); b.moveLeft(true);
        CHECK(b.selectedText() == "\xC3\xA9");
    }
    // Sanitising: breaks become one space, controls and bad UTF-8 are dropped.
    {
        CHECK(TextEditBuffer::sanitize("cat\r\ndog\tfox\nowl") == "cat dog fox owl");
        CHECK(TextEditBuffer::sanitize(std::string("a\x01" "b\x7F" "c\x00" "d", 7)) == "abcd");
        CHECK(TextEditBuffer::sanitize("a\xC3" "b") == "ab");            // truncated sequence
        CHECK(TextEditBuffer::sanitize("a\xFF\x80" "b") == "ab");        // stray bytes
        CHECK(TextEditBuffer::sanitize("a\xC0\xAF" "b") == "ab");        // overlong
        CHECK(TextEditBuffer::sanitize("a\xC2\x85" "b") == "ab");        // C1 control
        CHECK(TextEditBuffer::sanitize("\xF0\x9F\x98\x80") == "\xF0\x9F\x98\x80");
        TextEditBuffer b;
        CHECK(!b.insert("\x01\x02") && !b.canUndo());
    }
    // Byte limit: cut on a character boundary; a selection makes room.
    {
        TextEditBuffer b(5);
        CHECK(b.insert("abc\xC3\xA9\xC3\xA9"));               // "abcéé" is 7 bytes
        CHECK(b.text() == "abc\xC3\xA9");
        CHECK(!b.insert("x", true));                           // full
        b.selectAll();
        CHECK(b.insert("x", true) && b.text() == "x");
    }
    // Numeric rules: what a seed / a LoRA strength may look like while typed.
    {
        CHECK(text_input::signedInteger("") && text_input::signedInteger("-")
              && text_input::signedInteger("-42") && text_input::signedInteger("007"));
        CHECK(!text_input::signedInteger("4-2") && !text_input::signedInteger("--1")
              && !text_input::signedInteger("1.5") && !text_input::signedInteger("12a"));
        CHECK(text_input::decimal("") && text_input::decimal(".") && text_input::decimal("0.85")
              && text_input::decimal("1.") && text_input::decimal(".5"));
        CHECK(!text_input::decimal("1.2.3") && !text_input::decimal("-1") && !text_input::decimal("1e3"));
    }
    // A buffer with a rule: typing, paste, selection, limit, undo.
    {
        TextEditBuffer b(20, text_input::signedInteger);
        CHECK(!b.insert("a", true) && b.text().empty() && !b.canUndo());   // refused: no undo step
        for (const char* k : {"1", "2", "x", "3"}) b.insert(k, true);
        CHECK(b.text() == "123");
        CHECK(!b.insert("-", true) && b.text() == "123");      // '-' only in front
        b.moveHome();
        CHECK(b.insert("-", true) && b.text() == "-123");
        CHECK(b.caret() == 1);
        b.moveHome();
        CHECK(!b.insert("5", true) && b.text() == "-123");     // nothing goes before the '-'
        // A paste keeps what fits; it replaces the selection.
        b.selectAll();
        CHECK(b.insert("seed: 12 34-5\n") && b.text() == "12345");
        CHECK(b.undo() && b.text() == "-123");
        // Nothing kept: the selection stays as it was.
        b.selectAll();
        CHECK(!b.insert("abc") && b.text() == "-123" && b.selectedText() == "-123");
        // Partial selection, replaced by typing.
        b.setText("123456");
        b.setCaret(1); b.setCaret(4, true);
        CHECK(b.insert("9", true) && b.text() == "19" "56");
        // The limit counts what is kept, not what was pasted.
        b.setText("");
        CHECK(b.insert("a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0u1v2") && b.text() == "12345678901234567890");
        CHECK(!b.insert("1", true));

        TextEditBuffer s(8, text_input::decimal);
        for (const char* k : {"0", ".", "8", ".", "5"}) s.insert(k, true);
        CHECK(s.text() == "0.85");
        s.selectAll();
        CHECK(s.insert("1.2.3") && s.text() == "1.23");        // second '.' dropped
        // A '.' may be typed again once the selection that held the first is replaced.
        s.setCaret(1); s.setCaret(2, true);
        CHECK(s.selectedText() == "." && s.insert(".", true) && s.text() == "1.23");
        CHECK(s.backspace() && s.text() == "123");
    }
    // Undo / redo. Typing is undone word by word.
    {
        TextEditBuffer b;
        for (const char* k : {"r", "e", "d", " ", "c", "a", "p", "e"}) b.insert(k, true);
        CHECK(b.text() == "red cape");
        CHECK(b.undo() && b.text() == "red");
        CHECK(b.undo() && b.text().empty());
        CHECK(!b.undo());
        CHECK(b.redo() && b.text() == "red");
        CHECK(b.redo() && b.text() == "red cape");
        CHECK(!b.redo());
        // Moving the caret ends the group; a new edit drops the redo history.
        b.moveLeft(); b.moveRight();
        b.insert("s", true);
        CHECK(b.undo() && b.text() == "red cape");
        b.insert(", gold");                                    // a paste: its own step
        CHECK(!b.canRedo());
        b.backspace(); b.backspace();
        CHECK(b.text() == "red cape, go");
        CHECK(b.undo() && b.text() == "red cape, gold");       // erasing is one step
        CHECK(b.undo() && b.text() == "red cape");
        // Undo restores the selection a replace started from.
        b.selectAll();
        b.insert("x");
        CHECK(b.undo() && b.text() == "red cape" && b.selectedText() == "red cape");
        b.cut();
        CHECK(b.text().empty() && b.undo() && b.text() == "red cape");
    }
    // Word movement and word selection (Ctrl+arrows, double-click).
    {
        TextEditBuffer b;
        b.setText("a knight, ch\xC3\xA2teau_fort  x2");     // "a knight, château_fort  x2"
        b.moveWordLeft();
        CHECK(b.caret() == 25);                            // before "x2"
        b.moveWordLeft();
        CHECK(b.caret() == 10);                            // before "château_fort"
        b.moveWordLeft(true);
        CHECK(b.selectedText() == "knight, ");
        b.moveHome();
        // Ctrl+Right goes to the START of the next word (it used to stop at the
        // end of the word, unlike Windows text fields).
        b.moveWordRight();
        CHECK(b.caret() == 2);                             // before "knight"
        b.moveWordRight(); b.moveWordRight();
        CHECK(b.caret() == 25);                            // before "x2"
        b.moveWordRight();
        CHECK(b.caret() == 27);                            // no next word: the end
        b.moveWordRight();
        CHECK(b.caret() == 27);
        b.setCaret(4);                                     // inside "knight"
        b.moveWordRight(true);
        CHECK(b.selectedText() == "ight, ");
        b.selectWordAt(4);
        CHECK(b.selectedText() == "knight" && b.caret() == 8);
        b.selectWordAt(8);                                 // right after the word
        CHECK(b.selectedText() == "knight");
        b.selectWordAt(13);                                // inside the 2-byte â
        CHECK(b.selectedText() == "ch\xC3\xA2teau_fort");
        b.selectWordAt(24);                                // in the double space
        CHECK(b.selectedText() == "  ");
        b.selectWordAt(27);                                // at the very end
        CHECK(b.selectedText() == "x2");
        TextEditBuffer empty;
        empty.selectWordAt(0);
        empty.moveWordLeft(); empty.moveWordRight();
        CHECK(!empty.hasSelection() && empty.caret() == 0);
    }
    // An edit made on the user's behalf is one undoable step; loading clears.
    {
        TextEditBuffer b;
        b.setText("a knight");
        b.replaceAll("a knight, golden hour");
        CHECK(b.caret() == 21);
        CHECK(b.undo() && b.text() == "a knight");
        CHECK(b.redo() && b.text() == "a knight, golden hour");
        b.replaceAll("a knight, golden hour");                 // unchanged: no step
        CHECK(b.undo() && b.text() == "a knight" && !b.canUndo());
        b.insert("!");
        b.setText("preset");
        CHECK(!b.canUndo() && !b.canRedo());
    }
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
